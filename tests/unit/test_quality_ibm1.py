"""Tests for the statistical aligner.

The question these answer is not "does the code run" but "does the model learn
the correspondence it claims to learn, and does it refuse to claim more". Each
test is built so that the right answer is knowable independently of the
implementation: a toy bitext with a correspondence the test itself defines.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from fidelqubee.quality.ibm1 import (
    NULL,
    RARE,
    BidirectionalAligner,
    Ibm1Model,
    Vocabulary,
    tokenize,
)


def toy_bitext() -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """A bitext where every word has exactly one correct counterpart.

    Each word appears in several different sentences, so expectation
    maximization has the co-occurrence evidence it needs to resolve each pair,
    and a model that learned nothing would spread mass evenly instead.
    """
    vocabulary = [("bet", "mana"), ("wuha", "bishaan"), ("sew", "nama"), ("tiru", "gaarii")]
    pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for index, (source, target) in enumerate(vocabulary):
        other = vocabulary[(index + 1) % len(vocabulary)]
        pairs.append(((source,), (target,)))
        pairs.append(((source, other[0]), (target, other[1])))
        pairs.append(((other[0], source), (other[1], target)))
    return pairs


def test_expectation_maximization_recovers_the_intended_word_correspondence() -> None:
    model = Ibm1Model.train(toy_bitext(), iterations=20, min_count=1)
    for source, target in (("bet", "mana"), ("wuha", "bishaan"), ("sew", "nama")):
        correct = model.probability(source, target)
        wrong = max(
            model.probability(source, other)
            for other in ("mana", "bishaan", "nama", "gaarii")
            if other != target
        )
        assert correct > wrong, f"{source} should prefer {target}, got {correct} vs {wrong}"


def test_perplexity_falls_on_every_iteration() -> None:
    """Model 1's likelihood is concave, so EM can never make the fit worse.

    A rise here means the re-estimation step is wrong, which is the single most
    likely defect in an EM implementation and the hardest to notice from output
    that still looks plausible.
    """
    model = Ibm1Model.train(toy_bitext(), iterations=8, min_count=1)
    curve = model.perplexity_per_iteration
    assert len(curve) == 8
    assert all(later <= earlier + 1e-9 for earlier, later in pairwise(curve)), curve


def test_a_true_pair_outscores_a_mismatched_one() -> None:
    model = Ibm1Model.train(toy_bitext(), iterations=20, min_count=1)
    true_score = model.normalized_score(("bet", "sew"), ("mana", "nama"))
    swapped = model.normalized_score(("bet", "sew"), ("bishaan", "gaarii"))
    assert true_score > swapped


def test_length_does_not_invert_the_ranking_of_correct_against_incorrect() -> None:
    """Every correct pair must outscore every incorrect one, at any length.

    This is the property the per-word normalization exists for, and it is not
    the same as "length changes nothing": Model 1 divides by the source length
    plus one for the null word, so a longer source spreads its mass differently
    and the absolute score does move. What must never happen is a long correct
    pair scoring below a short wrong one, because then the ranking is reading
    length instead of correspondence.
    """
    model = Ibm1Model.train(toy_bitext(), iterations=20, min_count=1)
    correct = [
        model.normalized_score(("bet",), ("mana",)),
        model.normalized_score(("bet", "sew"), ("mana", "nama")),
        model.normalized_score(("bet", "sew", "wuha"), ("mana", "nama", "bishaan")),
    ]
    incorrect = [
        model.normalized_score(("bet",), ("bishaan",)),
        model.normalized_score(("bet", "sew"), ("bishaan", "gaarii")),
        model.normalized_score(("bet", "sew", "wuha"), ("gaarii", "bishaan", "nama")),
    ]
    assert min(correct) > max(incorrect), (correct, incorrect)


def test_an_empty_target_scores_at_the_floor_rather_than_crashing() -> None:
    model = Ibm1Model.train(toy_bitext(), iterations=2, min_count=1)
    assert model.normalized_score(("bet",), ()) == -32.0


def test_an_unseen_target_word_floors_instead_of_raising_or_returning_zero() -> None:
    """A zero would rank an unknown word as a perfect match. The floor must bite."""
    model = Ibm1Model.train(toy_bitext(), iterations=5, min_count=1)
    unseen = model.normalized_score(("bet",), ("qubee",))
    known = model.normalized_score(("bet",), ("mana",))
    assert unseen < known
    assert unseen == -32.0


def test_training_on_nothing_is_an_error_not_an_empty_model() -> None:
    with pytest.raises(ValueError, match="at least one sentence pair"):
        Ibm1Model.train([])


def test_rare_types_are_folded_and_the_fold_is_counted() -> None:
    counts = {"common": 5, "also_common": 2, "rare": 1, "rarer": 1}
    vocabulary = Vocabulary.build(counts, min_count=2)
    assert vocabulary.kept_types == 2
    assert vocabulary.folded_types == 2
    assert vocabulary.ids(["rare", "rarer"]) == (
        vocabulary.index[RARE],
        vocabulary.index[RARE],
    )
    assert vocabulary.index["common"] != vocabulary.index[RARE]


def test_the_null_source_word_is_always_available_to_align_to() -> None:
    """Model 1 needs a null source for target words with no counterpart.

    Without it, an inserted word on the target side forces its probability mass
    onto an unrelated source word and corrupts that word's whole distribution.
    """
    model = Ibm1Model.train(toy_bitext(), iterations=3, min_count=1)
    assert NULL in model.source_vocab.index
    assert model.probability(NULL, "mana") > 0.0


def test_both_directions_are_fitted_and_are_not_the_same_model() -> None:
    aligner = BidirectionalAligner.train(
        [("bet sew", "mana nama"), ("wuha tiru", "bishaan gaarii")] * 4,
        iterations=5,
        min_count=1,
    )
    assert aligner.forward.target_vocab.index.keys() != aligner.forward.source_vocab.index.keys()
    assert aligner.backward.source_vocab.index.keys() == aligner.forward.target_vocab.index.keys()


def test_direction_disagreement_is_reported_separately_from_the_combined_score() -> None:
    aligner = BidirectionalAligner.train(
        [("bet sew", "mana nama")] * 6 + [("wuha", "bishaan")] * 6,
        iterations=10,
        min_count=1,
    )
    score = aligner.score("bet sew", "mana nama")
    assert score.symmetric == pytest.approx((score.amharic_to_oromo + score.oromo_to_amharic) / 2)
    assert score.disagreement == abs(score.amharic_to_oromo - score.oromo_to_amharic)


def test_tokenization_never_merges_or_drops_repeated_letters() -> None:
    """Afaan Oromoo vowel length and gemination are phonemic.

    The project forbids collapsing them anywhere. The aligner tokenizes text, so
    this pins that tokenization is a split and nothing else.
    """
    text = "Jaalalli mootummaa haaraa dhufaatii"
    assert " ".join(tokenize(text)) == text
    assert tokenize("aa bb cc") == ("aa", "bb", "cc")
