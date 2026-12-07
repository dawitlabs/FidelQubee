"""Mechanical compatibility tests for the mBART-50 adaptation design.

Every test here runs on a randomly initialized model of roughly fifty thousand
parameters. They establish that the tensors line up, that gradients reach the
rows the adaptation depends on, and that a checkpoint survives a round trip.
They establish nothing about translation quality, which needs real weights and
a training run, and none of them is evidence of any.

The checks are worth running precisely because the failures they catch are
quiet: a stale logits bias, an untied output projection, a language token whose
embedding never receives a gradient. Each of those trains happily and produces
a falling loss.
"""

from __future__ import annotations

import pytest
import torch
from transformers import MBartForConditionalGeneration

from fidelqubee.models import mbart_adaptation as adaptation

VOCAB = 128
SOURCE = torch.tensor([[10, 11, 12, 13, 2]])
TARGET = torch.tensor([[20, 21, 22, 2]])


@pytest.fixture
def model() -> MBartForConditionalGeneration:
    torch.manual_seed(20261207)
    return MBartForConditionalGeneration(adaptation.tiny_config(VOCAB))


@pytest.fixture
def extended(
    model: MBartForConditionalGeneration,
) -> tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension]:
    return model, adaptation.extend_vocabulary(model)


class TestVocabularyExtension:
    def test_the_two_language_tokens_are_appended(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        _, result = extended
        assert result.vocabulary_before == VOCAB
        assert result.vocabulary_after == VOCAB + 2
        assert result.token_ids == (VOCAB, VOCAB + 1)

    def test_existing_token_ids_keep_their_embeddings(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """The reason the tokens are appended rather than inserted.

        An inserted token shifts every id above it, repointing the whole
        pretrained embedding table at the wrong rows. Nothing about the model's
        shape would look wrong afterwards.
        """
        _, result = extended
        assert result.existing_ids_unchanged

    def test_the_output_projection_grows_with_the_input_embeddings(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        _, result = extended
        assert result.output_projection_resized
        assert result.embeddings_still_tied

    def test_the_final_logits_bias_buffer_grows_too(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """The trap. It is a buffer, not a parameter, so it is easy to miss.

        Left at the old width, an encoder-only forward pass still succeeds and
        the failure arrives when logits are produced, which is after training has
        started.
        """
        _, result = extended
        assert result.final_logits_bias_shape == (1, VOCAB + 2)
        assert result.final_logits_bias_resized

    def test_the_extension_reports_itself_mechanically_sound(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        _, result = extended
        assert result.mechanically_sound

    def test_the_new_language_codes_match_the_codes_used_everywhere_else(self) -> None:
        """One naming scheme per language across the repository, not two."""
        assert adaptation.NEW_LANGUAGE_CODES == ("amh_Ethi", "gaz_Latn")


class TestEmbeddingInitialization:
    def test_the_new_rows_land_near_the_existing_language_tokens(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, result = extended
        initialization = adaptation.initialize_from_language_tokens(
            model, result.token_ids, existing_language_ids=[3, 4, 5, 6]
        )
        assert (
            initialization.distance_to_language_token_centroid
            < initialization.distance_to_vocabulary_centroid
        )

    def test_the_two_new_rows_are_not_identical(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """Identical rows would have identical gradients forever.

        Two tokens that must come to mean different things cannot start as the
        same vector: nothing in training breaks that symmetry.
        """
        model, result = extended
        initialization = adaptation.initialize_from_language_tokens(
            model, result.token_ids, existing_language_ids=[3, 4, 5, 6]
        )
        assert initialization.rows_are_distinct

    def test_initialization_is_deterministic(self) -> None:
        def run() -> tuple[float, ...]:
            torch.manual_seed(20261207)
            fresh = MBartForConditionalGeneration(adaptation.tiny_config(VOCAB))
            result = adaptation.extend_vocabulary(fresh)
            return adaptation.initialize_from_language_tokens(
                fresh, result.token_ids, existing_language_ids=[3, 4, 5, 6]
            ).row_norms

        assert run() == run()

    def test_zero_noise_makes_the_rows_identical(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """The negative control for the symmetry test above."""
        model, result = extended
        initialization = adaptation.initialize_from_language_tokens(
            model, result.token_ids, existing_language_ids=[3, 4, 5, 6], noise=0.0
        )
        assert not initialization.rows_are_distinct


class TestDecoderConditioning:
    def test_the_target_language_token_reaches_position_zero(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, result = extended
        conditioning = adaptation.check_decoder_conditioning(model, SOURCE, result.token_ids)
        assert conditioning.forced_correctly
        assert conditioning.first_generated_token == result.token_ids[0]

    def test_changing_the_language_token_changes_the_continuation(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """The part that generalizes to real weights.

        On an untrained model the continuations are arbitrary. That they differ
        at all is the evidence the token is read rather than ignored, which is
        the mechanism direction control depends on.
        """
        model, result = extended
        adaptation.initialize_from_language_tokens(
            model, result.token_ids, existing_language_ids=[3, 4, 5, 6], noise=1.0
        )
        conditioning = adaptation.check_decoder_conditioning(model, SOURCE, result.token_ids)
        assert conditioning.distinct_outputs_per_language


class TestGradientFlow:
    def test_a_forward_and_backward_pass_completes(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, result = extended
        flow = adaptation.check_gradient_flow(model, SOURCE, TARGET, result.token_ids)
        assert flow.loss_is_finite

    def test_the_new_language_rows_receive_gradient_when_they_appear_in_the_labels(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """What the whole adaptation depends on.

        A resize that returned a detached tensor leaves these rows frozen.
        Training would run, the loss would fall, and the language token would
        never learn to mean anything.
        """
        model, result = extended
        labels = torch.tensor([[result.token_ids[0], 21, 22, 2]])
        flow = adaptation.check_gradient_flow(model, SOURCE, labels, result.token_ids)
        assert flow.new_rows_received_gradient
        assert flow.new_row_gradient_norm > 0.0
        assert flow.trainable

    def test_every_trainable_parameter_receives_a_gradient(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, result = extended
        flow = adaptation.check_gradient_flow(model, SOURCE, TARGET, result.token_ids)
        assert flow.parameters_without_gradient == ()


class TestRoundTrip:
    def test_the_adapted_model_survives_save_and_reload(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, result = extended
        adaptation.initialize_from_language_tokens(
            model, result.token_ids, existing_language_ids=[3, 4, 5, 6]
        )
        trip = adaptation.check_round_trip(model, SOURCE)
        assert trip.vocabulary_after_reload == VOCAB + 2
        assert trip.weights_identical
        assert trip.survives

    def test_the_resized_logits_bias_is_preserved_across_the_round_trip(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        model, _ = extended
        assert adaptation.check_round_trip(model, SOURCE).final_logits_bias_preserved

    def test_the_reloaded_model_produces_identical_logits(
        self,
        extended: tuple[MBartForConditionalGeneration, adaptation.VocabularyExtension],
    ) -> None:
        """Weights can be saved correctly and re-tied wrongly.

        The only symptom of that is different output from a checkpoint whose
        weights compare equal, so logits are compared rather than weights alone.
        """
        model, _ = extended
        trip = adaptation.check_round_trip(model, SOURCE)
        assert trip.logits_identical
        assert trip.embeddings_still_tied
