"""Mechanical feasibility of adapting mBART-50 to amh_Ethi and gaz_Latn.

mBART-50's published language set covers fifty languages and neither of ours is
among them. That is a statement about its language tokens and its pretraining
data, not about whether the architecture can represent the text, and the two get
conflated. This module separates them and measures the second.

**What is established here is mechanical compatibility, not translation
ability.** Every check runs against a randomly initialized model a few tens of
thousands of parameters in size. A passing check says the tensors line up, the
gradients flow and the checkpoint survives a round trip. It says nothing
whatsoever about translation quality, which cannot be known before training on
real weights, and no claim about quality is made anywhere in this module.

The measured case for taking mBART-50 seriously, from the real
``sentencepiece.bpe.model`` over all 14,236 accepted pairs after normalization:

===========  ======================  ==================
tokenizer    amh_Ethi                gaz_Latn
===========  ======================  ==================
mBART-50     35.6 tok/sent, 4 unk    50.5 tok/sent, 0 unk
NLLB-200     34.2 tok/sent, 72 unk   36.8 tok/sent, 0 unk
===========  ======================  ==================

So mBART-50's subword vocabulary already represents both scripts: 4 unknown
tokens in 503,588, from three rare Ethiopic syllables (U+2D89 NYOA, U+1331 PHU,
U+2D90 CHOA), and none at all in Afaan Oromoo. Its 250k vocabulary holds 2,986
pieces containing Ethiopic characters. NLLB-200, which does officially support
both languages, produces more unknown tokens than mBART-50 does, most of them a
division slash rather than a letter.

Character coverage is therefore not the obstacle, and vocabulary extension is
not required to represent the corpus. Two things are genuinely missing: the
language tokens, which is an embedding-table change, and Afaan Oromoo
tokenization efficiency, which is a real cost at 50.5 tokens per sentence
against NLLB-200's 36.8, a 37% longer sequence for the same text.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import MBartConfig, MBartForConditionalGeneration

AMHARIC_CODE = "amh_Ethi"
GAZ_CODE = "gaz_Latn"
NEW_LANGUAGE_CODES = (AMHARIC_CODE, GAZ_CODE)
"""The two codes to add, written in NLLB-200's convention.

Deliberately not mBART-50's own ``xx_YY`` form. mBART-50 would spell these
``am_ET`` and something like ``om_ET``, but the project's records, language
identification and documentation all use the BCP-47-style codes throughout, and
a second naming scheme for the same two languages inside one repository is a
defect waiting to happen. The string is arbitrary to the model; consistency is
not arbitrary to the people reading it.
"""


def _weight(module: torch.nn.Module) -> torch.Tensor:
    """The weight tensor of an embedding or projection layer, narrowed once.

    ``nn.Module.__getattr__`` is typed as returning ``Tensor | Module``, so every
    ``.weight`` access needs narrowing. Doing it here keeps the checks themselves
    readable and raises if a layer ever stops having a tensor weight, rather than
    comparing a module to a tensor and quietly reporting a mismatch.
    """
    weight = module.weight
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"{type(module).__name__}.weight is not a tensor")
    return weight


def _input_weight(model: MBartForConditionalGeneration) -> torch.Tensor:
    return _weight(model.get_input_embeddings())


def _output_weight(model: MBartForConditionalGeneration) -> torch.Tensor:
    return _weight(model.get_output_embeddings())


def tiny_config(vocab_size: int = 128) -> MBartConfig:
    """A structurally faithful mBART that is small enough to run on a CPU.

    Same architecture, same tied-embedding behaviour, same
    ``final_logits_bias`` buffer and same decoder-conditioning path as the real
    checkpoint, at roughly fifty thousand parameters instead of 610 million.
    That is what makes these checks runnable in a test suite, and also what
    limits what they can prove.
    """
    return MBartConfig(
        vocab_size=vocab_size,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=64,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        forced_eos_token_id=2,
    )


@dataclass(frozen=True, slots=True)
class VocabularyExtension:
    """The result of appending language tokens and resizing the embeddings."""

    vocabulary_before: int
    vocabulary_after: int
    tokens_added: tuple[str, ...]
    token_ids: tuple[int, ...]
    existing_ids_unchanged: bool
    input_embeddings_resized: bool
    output_projection_resized: bool
    embeddings_still_tied: bool
    final_logits_bias_resized: bool
    final_logits_bias_shape: tuple[int, ...]

    @property
    def mechanically_sound(self) -> bool:
        return all(
            (
                self.existing_ids_unchanged,
                self.input_embeddings_resized,
                self.output_projection_resized,
                self.embeddings_still_tied,
                self.final_logits_bias_resized,
            )
        )

    def describe(self) -> dict[str, object]:
        return {
            "vocabulary_before": self.vocabulary_before,
            "vocabulary_after": self.vocabulary_after,
            "tokens_added": list(self.tokens_added),
            "token_ids": list(self.token_ids),
            "existing_ids_unchanged": self.existing_ids_unchanged,
            "input_embeddings_resized": self.input_embeddings_resized,
            "output_projection_resized": self.output_projection_resized,
            "embeddings_still_tied": self.embeddings_still_tied,
            "final_logits_bias_resized": self.final_logits_bias_resized,
            "final_logits_bias_shape": list(self.final_logits_bias_shape),
            "mechanically_sound": self.mechanically_sound,
        }


def extend_vocabulary(
    model: MBartForConditionalGeneration, codes: Sequence[str] = NEW_LANGUAGE_CODES
) -> VocabularyExtension:
    """Append ``codes`` to the vocabulary and grow every tied tensor with it.

    **Appended, never inserted.** A language token placed inside the existing
    vocabulary shifts every id above it, which silently repoints the whole
    pretrained embedding table. Appending leaves every existing id meaning what
    it meant, and the check below proves it for a sample of rows rather than
    assuming it.

    ``final_logits_bias`` is the trap worth naming: it is a registered buffer of
    shape ``[1, vocab_size]`` that is not a parameter and so is easy to forget.
    If it keeps the old width, the forward pass still succeeds on an encoder-only
    call and fails when logits are produced, which is after training has started.
    """
    before = int(_input_weight(model).shape[0])
    sample_ids = [0, 1, 2, before - 1]
    sample_rows = _input_weight(model)[sample_ids].detach().clone()

    after = before + len(codes)
    model.resize_token_embeddings(after)

    input_embeddings = _input_weight(model)
    output_projection = _output_weight(model)
    bias = getattr(model, "final_logits_bias", None)
    bias_shape = tuple(bias.shape) if bias is not None else ()

    return VocabularyExtension(
        vocabulary_before=before,
        vocabulary_after=int(input_embeddings.shape[0]),
        tokens_added=tuple(codes),
        token_ids=tuple(range(before, after)),
        existing_ids_unchanged=bool(
            torch.equal(input_embeddings[sample_ids].detach(), sample_rows)
        ),
        input_embeddings_resized=int(input_embeddings.shape[0]) == after,
        output_projection_resized=int(output_projection.shape[0]) == after,
        embeddings_still_tied=(input_embeddings.data_ptr() == output_projection.data_ptr()),
        final_logits_bias_resized=bias_shape == (1, after),
        final_logits_bias_shape=bias_shape,
    )


@dataclass(frozen=True, slots=True)
class EmbeddingInitialization:
    """Where the new language tokens' embedding rows were placed.

    A language token steers the entire decoder, so its row is not an ordinary
    new word. Transformers initializes new rows from a multivariate normal
    fitted to the old embeddings' mean and covariance, which is a reasonable
    default for a word and places a language token in the middle of the general
    vocabulary. Seeding from the centroid of the existing language tokens starts
    it among the rows that do the same job.

    Which converges better is an empirical question about real weights and is
    not answered here. The distances are reported so the choice is visible.
    """

    strategy: str
    distance_to_vocabulary_centroid: float
    distance_to_language_token_centroid: float
    rows_are_distinct: bool
    row_norms: tuple[float, ...]

    def describe(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "distance_to_vocabulary_centroid": round(self.distance_to_vocabulary_centroid, 4),
            "distance_to_language_token_centroid": round(
                self.distance_to_language_token_centroid, 4
            ),
            "rows_are_distinct": self.rows_are_distinct,
            "row_norms": [round(norm, 4) for norm in self.row_norms],
        }


def initialize_from_language_tokens(
    model: MBartForConditionalGeneration,
    new_ids: Sequence[int],
    existing_language_ids: Sequence[int],
    *,
    noise: float = 0.01,
    seed: int = 20261207,
) -> EmbeddingInitialization:
    """Seed each new language row from the existing language tokens' centroid.

    A small amount of noise is added per row. Without it both new tokens would
    hold identical vectors, and two tokens that must come to mean different
    things would start tied together with identical gradients, which is a
    symmetry nothing in training breaks.
    """
    generator = torch.Generator().manual_seed(seed)
    embeddings = _input_weight(model)
    with torch.no_grad():
        centroid = embeddings[list(existing_language_ids)].mean(dim=0)
        for row in new_ids:
            perturbation = torch.randn(centroid.shape, generator=generator) * noise
            embeddings[row] = centroid + perturbation
        vocabulary_centroid = embeddings.mean(dim=0)
        rows = embeddings[list(new_ids)]
        return EmbeddingInitialization(
            strategy="centroid of existing language tokens, plus per-row noise",
            distance_to_vocabulary_centroid=float((rows.mean(dim=0) - vocabulary_centroid).norm()),
            distance_to_language_token_centroid=float((rows.mean(dim=0) - centroid).norm()),
            rows_are_distinct=not torch.allclose(rows[0], rows[1]),
            row_norms=tuple(float(row.norm()) for row in rows),
        )


@dataclass(frozen=True, slots=True)
class DecoderConditioning:
    """Whether the target language token actually steers decoding."""

    target_token_id: int
    first_generated_token: int
    forced_correctly: bool
    distinct_outputs_per_language: bool
    outputs: tuple[tuple[int, ...], ...]

    def describe(self) -> dict[str, object]:
        return {
            "target_token_id": self.target_token_id,
            "first_generated_token": self.first_generated_token,
            "forced_correctly": self.forced_correctly,
            "distinct_outputs_per_language": self.distinct_outputs_per_language,
            "outputs": [list(row) for row in self.outputs],
        }


def check_decoder_conditioning(
    model: MBartForConditionalGeneration,
    source_ids: torch.Tensor,
    language_ids: Sequence[int],
    *,
    max_new_tokens: int = 6,
) -> DecoderConditioning:
    """Decode the same source once per target language token.

    mBART conditions direction by starting the decoder on the target language
    token, so the mechanism to verify is that the token reaches position zero and
    that changing it changes the continuation. On an untrained model the
    continuations are arbitrary; that they *differ* is the evidence that the
    token is read rather than ignored, and it is the only part of this that
    generalizes to real weights.
    """
    model.eval()
    outputs: list[tuple[int, ...]] = []
    with torch.no_grad():
        for language_id in language_ids:
            generated = model.generate(
                input_ids=source_ids,
                decoder_start_token_id=language_id,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
            )
            outputs.append(tuple(int(token) for token in generated[0]))
    first = outputs[0][0]
    return DecoderConditioning(
        target_token_id=int(language_ids[0]),
        first_generated_token=first,
        forced_correctly=all(
            row[0] == language_id for row, language_id in zip(outputs, language_ids, strict=True)
        ),
        distinct_outputs_per_language=len({row[1:] for row in outputs}) > 1,
        outputs=tuple(outputs),
    )


@dataclass(frozen=True, slots=True)
class GradientFlow:
    """Whether a backward pass reaches the newly added rows."""

    loss: float
    loss_is_finite: bool
    new_rows_received_gradient: bool
    new_row_gradient_norm: float
    parameters_without_gradient: tuple[str, ...]

    @property
    def trainable(self) -> bool:
        return self.loss_is_finite and self.new_rows_received_gradient

    def describe(self) -> dict[str, object]:
        return {
            "loss": round(self.loss, 4),
            "loss_is_finite": self.loss_is_finite,
            "new_rows_received_gradient": self.new_rows_received_gradient,
            "new_row_gradient_norm": round(self.new_row_gradient_norm, 6),
            "parameters_without_gradient": list(self.parameters_without_gradient),
            "trainable": self.trainable,
        }


def check_gradient_flow(
    model: MBartForConditionalGeneration,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
    new_ids: Sequence[int],
) -> GradientFlow:
    """Run one forward and backward pass and inspect the new rows' gradient.

    The row that matters is the new language token's. A resize that produced a
    detached tensor, or a token that never appears in the labels, leaves that row
    with no gradient: training would run, report a falling loss, and never move
    the embedding the whole adaptation depends on.
    """
    model.train()
    model.zero_grad(set_to_none=True)
    output = model(input_ids=source_ids, labels=target_ids)
    output.loss.backward()

    embeddings = _input_weight(model)
    gradient = embeddings.grad
    new_row_gradient = float(gradient[list(new_ids)].norm()) if gradient is not None else 0.0
    missing = tuple(
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    )
    loss = float(output.loss.detach())
    return GradientFlow(
        loss=loss,
        loss_is_finite=bool(torch.isfinite(output.loss.detach())),
        new_rows_received_gradient=new_row_gradient > 0.0,
        new_row_gradient_norm=new_row_gradient,
        parameters_without_gradient=missing,
    )


@dataclass(frozen=True, slots=True)
class RoundTrip:
    """Whether the adapted model survives being saved and loaded."""

    vocabulary_after_reload: int
    weights_identical: bool
    final_logits_bias_preserved: bool
    embeddings_still_tied: bool
    logits_identical: bool

    @property
    def survives(self) -> bool:
        return all(
            (
                self.weights_identical,
                self.final_logits_bias_preserved,
                self.embeddings_still_tied,
                self.logits_identical,
            )
        )

    def describe(self) -> dict[str, object]:
        return {
            "vocabulary_after_reload": self.vocabulary_after_reload,
            "weights_identical": self.weights_identical,
            "final_logits_bias_preserved": self.final_logits_bias_preserved,
            "embeddings_still_tied": self.embeddings_still_tied,
            "logits_identical": self.logits_identical,
            "survives": self.survives,
        }


def check_round_trip(model: MBartForConditionalGeneration, source_ids: torch.Tensor) -> RoundTrip:
    """Save the adapted model, load it back, and compare weights and logits.

    Comparing logits rather than only weights is the point. Tied embeddings and
    a resized buffer can both be saved correctly and re-tied wrongly, and the
    only symptom is different output from an identical-looking checkpoint.
    """
    model.eval()
    with torch.no_grad():
        before = model(input_ids=source_ids, decoder_input_ids=source_ids).logits.clone()

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "adapted"
        model.save_pretrained(path)
        reloaded = MBartForConditionalGeneration.from_pretrained(path)
        reloaded.eval()
        with torch.no_grad():
            after = reloaded(input_ids=source_ids, decoder_input_ids=source_ids).logits

        reloaded_bias = getattr(reloaded, "final_logits_bias", None)
        original_bias = getattr(model, "final_logits_bias", None)
        return RoundTrip(
            vocabulary_after_reload=int(_input_weight(reloaded).shape[0]),
            weights_identical=torch.equal(
                _input_weight(model).detach(),
                _input_weight(reloaded).detach(),
            ),
            final_logits_bias_preserved=(
                original_bias is not None
                and reloaded_bias is not None
                and torch.equal(original_bias, reloaded_bias)
            ),
            embeddings_still_tied=(
                _input_weight(reloaded).data_ptr() == _output_weight(reloaded).data_ptr()
            ),
            logits_identical=torch.equal(before, after),
        )
