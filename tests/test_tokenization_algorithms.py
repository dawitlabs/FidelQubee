"""The reference BPE and Unigram implementations, and the growth argument."""

from __future__ import annotations

import pytest

from fidelqubee.tokenization.algorithms import (
    WORD_END,
    bpe_segment,
    bpe_vocabulary,
    character_tokenize,
    learn_bpe,
    unigram_seed_vocabulary,
    viterbi_segment,
    vocabulary_growth,
    word_counts,
    word_tokenize,
)

OROMO = (
    "mana kana keessatti nama baayyee jira",
    "mana isaa keessatti nama tokko jira",
    "manatti deebi'e nama baayyee argee",
    "lafa laafaa fi lafa jabaa adda baasuu",
)
AMHARIC = (
    "ተማሪዎች ትምህርት ቤት ሄዱ",
    "ተማሪው ትምህርት ቤት ሄደ",
    "ትምህርት ቤቱ ትልቅ ነው",
)


def test_merges_are_learned_in_descending_frequency() -> None:
    merges = learn_bpe(OROMO, merges=20)
    frequencies = [m.frequency for m in merges]
    assert frequencies == sorted(frequencies, reverse=True)
    assert all(m.frequency >= 1 for m in merges)


def test_min_frequency_excludes_rare_pairs() -> None:
    assert learn_bpe(OROMO, merges=50, min_frequency=1000) == ()


def test_segmentation_is_lossless_after_stripping_the_word_end_marker() -> None:
    merges = learn_bpe(OROMO, merges=60)
    for word in ("manatti", "keessatti", "laafaa", "dhaga'amaa"):
        pieces = bpe_segment(word, merges)
        assert "".join(pieces).replace(WORD_END, "") == word


def test_a_word_absent_from_training_still_segments() -> None:
    """The property that makes subword tokenization worth the fertility cost."""
    merges = learn_bpe(OROMO, merges=60)
    pieces = bpe_segment("barsiisummaa", merges)
    assert "".join(pieces).replace(WORD_END, "") == "barsiisummaa"


def test_viterbi_recovers_a_stem_that_bpe_splits_through() -> None:
    """Recorded as an observation about two algorithms, not about morphology.

    BPE replays frequency-ordered merges and Viterbi maximizes the probability
    of a whole segmentation, so they disagree here. That ``mana`` is the stem is
    a fact about Afaan Oromoo; that Viterbi found it is a coincidence of this
    sample until a native speaker says otherwise.
    """
    merges = learn_bpe(OROMO, merges=60)
    pieces = unigram_seed_vocabulary(OROMO)
    seeds = {p.piece: p.log_probability for p in pieces}
    bpe = bpe_segment("manatti", merges)
    viterbi = viterbi_segment("manatti", seeds)
    assert "".join(viterbi.pieces) == "manatti"
    assert viterbi.pieces != bpe


def test_viterbi_prefers_the_higher_probability_path() -> None:
    vocabulary = {"m": -8.0, "a": -8.0, "ma": -1.0, "na": -1.0, "man": -7.0}
    assert viterbi_segment("mana", vocabulary).pieces == ("ma", "na")


def test_viterbi_log_probability_is_the_sum_of_its_pieces() -> None:
    vocabulary = {"ma": -1.5, "na": -2.5}
    segmentation = viterbi_segment("mana", vocabulary)
    assert segmentation.log_probability == pytest.approx(-4.0)


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_input_segments_to_nothing(text: str) -> None:
    merges = learn_bpe(OROMO, merges=10)
    assert word_tokenize(text) == ()
    assert bpe_segment(text.strip(), merges) == ()
    assert viterbi_segment(text.strip(), {}).pieces == ()


def test_character_tokenization_is_lossless() -> None:
    text = "ja'a ሰላም"
    assert "".join(character_tokenize(text)) == text


def test_most_word_types_are_seen_exactly_once() -> None:
    """The cost of a word-level vocabulary, in the form these corpora can show.

    Character types do not outgrow word types on a sample this small, and for
    Amharic they never will at this size: the Fidel syllabary has a larger
    inventory than three sentences have distinct words. The claim that word
    types grow without bound needs the real corpus, and the Phase B artifact
    measures it there. What a toy corpus does show is the hapax rate, which is
    the same problem seen from the other end: a word vocabulary fitted here
    would have one example for most of its entries.
    """
    for corpus in (OROMO, AMHARIC):
        growth = vocabulary_growth(corpus)
        assert growth["hapax_word_types"] / growth["word_types"] > 0.5


def test_bpe_vocabulary_contains_every_piece_the_segmenter_emits() -> None:
    merges = learn_bpe(AMHARIC, merges=40)
    vocabulary = set(bpe_vocabulary(AMHARIC, merges))
    for word in word_counts(AMHARIC):
        assert set(bpe_segment(word, merges)) <= vocabulary
