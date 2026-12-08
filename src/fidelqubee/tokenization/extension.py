"""Extend a pretrained vocabulary without disturbing the identities already in it.

**The invariant.** A pretrained checkpoint's embedding row *n* means whatever
pretraining made it mean. Adding tokens must therefore append, never insert and
never renumber: if token id 84920 stops being ``▁ሰላም``, every one of the
600 million pretrained parameters that learned to expect it is now wrong, and
nothing reports the mismatch because the shapes still line up. Round 04 checks
the invariant on the real 256k and 250k vocabularies rather than on a toy, since
the thing that would break it is the tokenizer's own ``add_tokens`` behaviour.

**Two cases, two reasons.** mBART-50 needs language tokens, because it has none
for either project language. NLLB-200 does not: it already declares both
``amh_Ethi`` and ``gaz_Latn``, and Round 02 measured 0.0077% unknown tokens on
Amharic and none on Afaan Oromoo, so there is no coverage case for extending it.
Extension is nevertheless measured for NLLB as the cost side of a Round 05
decision, because adding frequent whole words would shorten sequences and the
question is what that costs in parameters. The default recommendation stays
"change nothing", and ``docs/decisions/ADR-006-model-language-conditioning.md``
records why.

**Added tokens match as substrings unless told not to.** A plain string passed
to ``add_tokens`` becomes an ``AddedToken`` with ``single_word=False``, and the
fast tokenizer's added-token matcher then splits the input at every occurrence
of that string *anywhere*, before the SentencePiece model sees it. Adding the
2,000 commonest authorized words includes ``f``, which stands alone as a token
in this corpus, and ``lafa`` then tokenizes as ``▁la | f | ▁a`` and decodes as
``'laf a'``. Afaan Oromoo vowel length and gemination do not survive that, so
the extended candidate failed OM-01 and OM-02 outright and its fertility rose
from 2.27 to 2.84 because the matcher was shredding ordinary words. Passing
``AddedToken(word, single_word=True, normalized=False)`` fixes both, and
:class:`IdentityAudit` now measures the round trip so the defect cannot recur
silently.

**What the parameter arithmetic is.** Both checkpoints tie the input embedding
to the output projection, so one appended token costs ``model_dimension``
parameters and not twice that. At NLLB's 1024 dimensions a token is 1,024
parameters, 4 KiB in float32: the cost of extension is negligible and the cost
of the *existing* table is not, at 262 million parameters for 256,204 pieces,
which is 43% of a 615-million-parameter checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from tokenizers import AddedToken
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from fidelqubee.tokenization.pretrained import token_id


@dataclass(frozen=True, slots=True)
class IdentityAudit:
    """Whether extension left the pretrained token identities alone.

    :param probe_tokens_checked: a sample of existing pieces whose ids are
        compared before and after. Sampled across the whole id range rather than
        from the top, because an insertion at the front shifts everything and an
        insertion in the middle shifts only part.
    :param special_token_ids_unchanged: checked separately from ordinary pieces
        because a tokenizer may renumber specials while preserving pieces, and
        the pad and eos ids are referenced by the model config, the collator and
        the generation loop.
    """

    tokenizer: str
    length_before: int
    length_after: int
    tokens_requested: tuple[str, ...]
    tokens_added: int
    new_token_ids: tuple[int, ...]
    probe_tokens_checked: int
    probe_ids_unchanged: bool
    first_changed_probe: str
    special_token_ids_unchanged: bool
    new_ids_are_contiguous_and_appended: bool
    reported_added: int
    length_delta: int
    round_trip_probes_checked: int
    round_trip_preserved: bool
    first_round_trip_failure: str

    @property
    def count_disagreement(self) -> str:
        """``add_tokens``' return value against the length it produced.

        Transformers reported 2,000 added for a request of 2,000 words while
        ``len(tokenizer)`` grew by 1,829: 171 of the words were already pieces
        in the vocabulary. The length delta is the authoritative count and is
        what :attr:`tokens_added` carries; the reported figure is kept so the
        disagreement is visible rather than quietly reconciled.
        """
        if self.reported_added == self.length_delta:
            return ""
        return (
            f"add_tokens reported {self.reported_added} added while len() grew "
            f"by {self.length_delta}; the length delta is authoritative"
        )

    @property
    def holds(self) -> bool:
        return (
            self.probe_ids_unchanged
            and self.special_token_ids_unchanged
            and self.new_ids_are_contiguous_and_appended
            and self.round_trip_preserved
        )

    def describe(self) -> dict[str, object]:
        return {
            "tokenizer": self.tokenizer,
            "len_before": self.length_before,
            "len_after": self.length_after,
            "tokens_requested": list(self.tokens_requested),
            "tokens_added": self.tokens_added,
            "reported_added_by_transformers": self.reported_added,
            "length_delta": self.length_delta,
            "count_disagreement": self.count_disagreement,
            "new_token_ids_first_and_last": (
                [self.new_token_ids[0], self.new_token_ids[-1]]
                if self.new_token_ids
                else []
            ),
            "requested_tokens_already_in_the_vocabulary": (
                len(self.tokens_requested) - len(self.new_token_ids)
            ),
            "probe_tokens_checked": self.probe_tokens_checked,
            "probe_ids_unchanged": self.probe_ids_unchanged,
            "first_changed_probe": self.first_changed_probe,
            "special_token_ids_unchanged": self.special_token_ids_unchanged,
            "new_ids_are_contiguous_and_appended": (self.new_ids_are_contiguous_and_appended),
            "round_trip_probes_checked": self.round_trip_probes_checked,
            "round_trip_preserved": self.round_trip_preserved,
            "first_round_trip_failure": self.first_round_trip_failure,
            "identity_invariant_holds": self.holds,
        }


def _probe_tokens(tokenizer: PreTrainedTokenizerBase, count: int = 64) -> tuple[str, ...]:
    """Existing pieces spread evenly across the id range.

    Evenly spaced rather than random so the probe set is reproducible without
    carrying a seed, and so a shift affecting only high ids cannot be missed by
    a sample that happened to draw from the bottom.
    """
    size = len(tokenizer)
    step = max(1, size // count)
    ids = list(range(0, size, step))[:count]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return tuple(str(t) for t in tokens)


def _special_ids(tokenizer: PreTrainedTokenizerBase) -> dict[str, int | None]:
    return {
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
        "mask": tokenizer.mask_token_id,
    }


ROUND_TRIP_PROBES: tuple[str, ...] = (
    "lafa laafaa",
    "badaa baddaa",
    "mana manni",
    "ja'a ba'e",
    "ሰላም ነህ",
    "ፀሐይ ወጣች።",
)
"""Sentences whose round trip an extension must not break.

Four Afaan Oromoo minimal pairs for vowel length and gemination, a hudhaa, and
two Amharic sentences. These are the probes that caught the substring-matching
defect in the module docstring, so they live here rather than only in the test
file: an extension that breaks them must fail where it is performed.
"""


def extend_tokenizer(
    tokenizer: PreTrainedTokenizerBase,
    tokens: Sequence[str],
    *,
    name: str,
    as_special: bool = True,
    whole_word: bool = True,
) -> IdentityAudit:
    """Append ``tokens`` and audit that nothing already present moved.

    :param as_special: language tokens must be special, so that they survive
        ``skip_special_tokens`` on decode and are never split into pieces. An
        ordinary added token would be decoded back into the output text.
    :param whole_word: wrap each token in
        ``AddedToken(single_word=True, normalized=False)`` so the added-token
        matcher only fires on a complete whitespace-delimited word. Default
        ``True`` because ``False`` corrupts ordinary words: see the module
        docstring. It stays settable so the defect can be demonstrated rather
        than only described.

    Mutates ``tokenizer`` in place, which is what Transformers offers; the audit
    is taken around the mutation, so a caller that wants an untouched tokenizer
    must load a second one.
    """
    before_length = len(tokenizer)
    probes = _probe_tokens(tokenizer)
    before_probe_ids = [token_id(tokenizer, t) for t in probes]
    before_specials = _special_ids(tokenizer)

    def wrap(token: str) -> str | AddedToken:
        return AddedToken(token, single_word=True, normalized=False) if whole_word else token

    if as_special:
        # Transformers 5 renamed this keyword from replace_additional_special_tokens.
        # Passing the old name raises TypeError rather than being ignored, which is
        # the good outcome; it is named here so the rename is recorded.
        added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [wrap(t) for t in tokens]},
            replace_extra_special_tokens=False,
        )
    else:
        added = tokenizer.add_tokens([wrap(t) for t in tokens])

    after_probe_ids = [token_id(tokenizer, t) for t in probes]
    changed = [
        token
        for token, before, after in zip(probes, before_probe_ids, after_probe_ids, strict=True)
        if before != after
    ]
    requested_ids = tuple(token_id(tokenizer, piece) for piece in tokens)
    # A requested word already in the vocabulary keeps its existing id, which is
    # below before_length. Counting it as "not appended" would report a correct
    # extension as broken, so contiguity is checked over the ids that are
    # actually new and the rest are reported as already present.
    new_ids = tuple(i for i in requested_ids if i >= before_length)
    appended = bool(new_ids) and sorted(new_ids) == list(
        range(before_length, before_length + len(new_ids))
    )

    round_trip_failure = ""
    for probe in ROUND_TRIP_PROBES:
        decoded = tokenizer.decode(
            tokenizer(probe, add_special_tokens=False)["input_ids"],
            skip_special_tokens=True,
        )
        if decoded != probe:
            round_trip_failure = f"{probe!r} decoded as {decoded!r}"
            break

    length_after = len(tokenizer)
    return IdentityAudit(
        tokenizer=name,
        length_before=before_length,
        length_after=length_after,
        tokens_requested=tuple(tokens),
        tokens_added=length_after - before_length,
        new_token_ids=new_ids,
        probe_tokens_checked=len(probes),
        probe_ids_unchanged=not changed,
        first_changed_probe=changed[0] if changed else "",
        special_token_ids_unchanged=_special_ids(tokenizer) == before_specials,
        new_ids_are_contiguous_and_appended=appended,
        reported_added=int(added),
        length_delta=length_after - before_length,
        round_trip_probes_checked=len(ROUND_TRIP_PROBES),
        round_trip_preserved=not round_trip_failure,
        first_round_trip_failure=round_trip_failure,
    )


@dataclass(frozen=True, slots=True)
class EmbeddingResize:
    """What resizing the embedding table cost, and whether tying survived.

    :param rows_added: may exceed the number of tokens added. Transformers pads
        the table to a multiple of ``pad_to_multiple_of`` where asked, and the
        real NLLB checkpoint's table is already larger than its tokenizer, so
        the two counts are reported separately rather than assumed equal.
    """

    vocabulary_before: int
    vocabulary_after: int
    rows_added: int
    model_dimension: int
    parameters_added: int
    float32_bytes_added: int
    embeddings_tied_before: bool
    embeddings_tied_after: bool
    output_projection_resized: bool
    pretrained_rows_bit_identical: bool

    @property
    def sound(self) -> bool:
        return (
            self.embeddings_tied_after == self.embeddings_tied_before
            and self.output_projection_resized
            and self.pretrained_rows_bit_identical
        )

    def describe(self) -> dict[str, object]:
        return {
            "vocabulary_before": self.vocabulary_before,
            "vocabulary_after": self.vocabulary_after,
            "rows_added": self.rows_added,
            "model_dimension": self.model_dimension,
            "parameters_added": self.parameters_added,
            "float32_bytes_added": self.float32_bytes_added,
            "embeddings_tied_before": self.embeddings_tied_before,
            "embeddings_tied_after": self.embeddings_tied_after,
            "output_projection_resized": self.output_projection_resized,
            "pretrained_rows_bit_identical": self.pretrained_rows_bit_identical,
            "mechanically_sound": self.sound,
        }


def _weight(module: torch.nn.Module) -> torch.Tensor:
    weight = module.weight
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"{type(module).__name__}.weight is not a tensor")
    return weight


def resize_embeddings(
    model: PreTrainedModel,
    new_size: int,
) -> EmbeddingResize:
    """Resize a model's token embeddings and audit the result.

    The ``pretrained_rows_bit_identical`` check is the one that matters: a
    resize that reinitialized the existing rows would leave a model of the right
    shape and no pretraining, which is indistinguishable from a correct resize
    until training produces nonsense.
    """
    before_input = _weight(model.get_input_embeddings())
    before_output = _weight(model.get_output_embeddings())
    tied_before = before_input is before_output
    before_rows = int(before_input.shape[0])
    dimension = int(before_input.shape[1])
    snapshot = before_input.detach().clone()

    model.resize_token_embeddings(new_size)

    after_input = _weight(model.get_input_embeddings())
    after_output = _weight(model.get_output_embeddings())
    rows_added = int(after_input.shape[0]) - before_rows
    kept = min(before_rows, int(after_input.shape[0]))

    return EmbeddingResize(
        vocabulary_before=before_rows,
        vocabulary_after=int(after_input.shape[0]),
        rows_added=rows_added,
        model_dimension=dimension,
        parameters_added=rows_added * dimension,
        float32_bytes_added=rows_added * dimension * 4,
        embeddings_tied_before=tied_before,
        embeddings_tied_after=after_input is after_output,
        output_projection_resized=int(after_output.shape[0]) == int(after_input.shape[0]),
        pretrained_rows_bit_identical=bool(
            torch.equal(snapshot[:kept], after_input.detach()[:kept])
        ),
    )


@dataclass(frozen=True, slots=True)
class Initialization:
    """How a new embedding row was initialized, and how far from its neighbours.

    Distances are reported rather than scored. There is no measurement available
    here that says one initialization trains better; that needs a real
    checkpoint and GPU time, and Round 05 is where it belongs.
    """

    strategy: str
    rows: int
    distance_to_vocabulary_mean: float
    distance_to_reference_mean: float
    row_norms: tuple[float, ...]
    reference_norm_mean: float
    rows_are_distinct: bool

    def describe(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "rows": self.rows,
            "distance_to_vocabulary_mean": self.distance_to_vocabulary_mean,
            "distance_to_reference_mean": self.distance_to_reference_mean,
            "row_norms": list(self.row_norms),
            "reference_norm_mean": self.reference_norm_mean,
            "rows_are_distinct": self.rows_are_distinct,
        }


def initialize_from_subwords(
    model: PreTrainedModel,
    new_row_ids: Sequence[int],
    reference_ids: Mapping[int, Sequence[int]],
    *,
    noise: float = 1e-3,
    generator: torch.Generator | None = None,
) -> Initialization:
    """Initialize each new row as the mean of existing pieces that spell its meaning.

    The strategy the literature calls subword-informed initialization: a new
    token for a language gets the average of the pieces that already tokenize
    that language's name or its most frequent words, so it starts somewhere the
    pretrained space considers plausible rather than at random.

    :param reference_ids: new row id to the existing ids averaged into it. The
        caller supplies these because choosing them is a modelling decision, not
        a mechanical one, and it should be visible in the calling script.
    :param noise: breaks exact ties. Two language tokens initialized to the same
        centroid are the same vector, and a model cannot condition on a
        difference that does not exist; Round 03 measured exactly this and saw
        identical continuations for both languages.
    :raises ValueError: if a new row has no reference ids, since averaging an
        empty set silently yields zeros.
    """
    weight = _weight(model.get_input_embeddings())
    vocabulary_mean = weight.detach().mean(dim=0)
    reference_rows: list[torch.Tensor] = []

    with torch.no_grad():
        for row_id in new_row_ids:
            sources = reference_ids.get(row_id, ())
            if not sources:
                raise ValueError(
                    f"row {row_id} has no reference token ids; averaging nothing "
                    "would initialize it to zeros and look deliberate"
                )
            centroid = weight.detach()[list(sources)].mean(dim=0)
            reference_rows.append(centroid)
            perturbation = torch.randn(centroid.shape, generator=generator, dtype=centroid.dtype)
            weight[row_id] = centroid + noise * perturbation

    new_rows = weight.detach()[list(new_row_ids)]
    reference_stack = torch.stack(reference_rows)
    distinct = len({tuple(row.tolist()) for row in new_rows}) == len(new_row_ids)

    return Initialization(
        strategy="mean of referenced existing subword embeddings, plus noise",
        rows=len(new_row_ids),
        distance_to_vocabulary_mean=round(
            float((new_rows - vocabulary_mean).norm(dim=1).mean()), 6
        ),
        distance_to_reference_mean=round(float((new_rows - reference_stack).norm(dim=1).mean()), 6),
        row_norms=tuple(round(float(n), 6) for n in new_rows.norm(dim=1)),
        reference_norm_mean=round(float(weight.detach().norm(dim=1).mean()), 6),
        rows_are_distinct=distinct,
    )


def revision_match(
    tokenizer_length: int,
    model_vocabulary_size: int,
) -> dict[str, object]:
    """Whether a tokenizer and a model agree about how many tokens exist.

    The mismatch this catches is the normal state of affairs, not an error:
    NLLB-200's published checkpoint has 256,206 embedding rows against a
    tokenizer reporting 256,204, because the table is padded for efficiency. So
    the rule is directional. A model with *more* rows than the tokenizer is fine
    and the extra rows are unreachable. A model with *fewer* is fatal: the
    tokenizer can emit an id that indexes past the table, and the failure is an
    index error at a random step rather than at load time.
    """
    return {
        "tokenizer_length": tokenizer_length,
        "model_vocabulary_size": model_vocabulary_size,
        "difference": model_vocabulary_size - tokenizer_length,
        "model_has_unreachable_rows": model_vocabulary_size > tokenizer_length,
        "tokenizer_can_emit_out_of_range_ids": model_vocabulary_size < tokenizer_length,
        "safe": model_vocabulary_size >= tokenizer_length,
        "why_directional": (
            "Spare embedding rows are unreachable and harmless. Missing rows let "
            "the tokenizer emit an id past the end of the table, which fails at "
            "an arbitrary training step instead of at load time."
        ),
    }
