"""Language identification: script pre-filtering, the hard pairs, and its limits.

The hard cases are Afaan Oromoo against Somali (both Cushitic, both Latin) and
Amharic against Tigrinya (both Ethiopic). A Unicode script check cannot separate
either pair, which is why these tests exist alongside the script tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fidelqubee.collection.langid import (
    DETECTOR_NAME,
    UNKNOWN,
    ConfusionMatrix,
    LanguageIdentifier,
    character_ngrams,
    evaluate,
    normalize_for_lid,
    script_profile,
    truncate_words,
)

AMHARIC_TEXTS = [
    "ጤና ጥበቃ ሚኒስቴር አዲስ መመሪያ አወጣ",
    "ይህ የአማርኛ ዓረፍተ ነገር ነው እና ለሙከራ ይጠቅማል",
    "ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት",
    "ተማሪዎች ወደ ትምህርት ቤት ሄዱ እና ትምህርታቸውን ቀጠሉ",
    "መንግስት ለህዝቡ አገልግሎት ለመስጠት ቃል ገባ",
]
TIGRINYA_TEXTS = [
    "እዚ ናይ ትግርኛ ሓረግ እዩ ንፈተነ ድማ ይጠቅም",
    "ሚኒስትሪ ጥዕና ሓድሽ መምርሒ ኣውጺኡ ኣሎ",
    "ኤርትራ ኣብ ቀርኒ ኣፍሪቃ እትርከብ ሃገር እያ",
    "ተመሃሮ ናብ ቤት ትምህርቲ ከዱ ትምህርቶም ድማ ቀጸሉ",
    "መንግስቲ ንህዝቢ ኣገልግሎት ክህብ ቃል ኣትዩ",
]
OROMO_TEXTS = [
    "Ministeerri Fayyaa qajeelfama haaraa baase",
    "Kun hima afaan Oromoo ti qorannoof ni fayyada",
    "Itoophiyaa biyya Gaanfa Afrikaa keessatti argamtu dha",
    "Barattoonni mana barumsaa dhaqanii barumsa isaanii itti fufan",
    "Mootummaan hawaasaaf tajaajila kennuuf waadaa gale",
]
SOMALI_TEXTS = [
    "Wasaaradda Caafimaadka ayaa soo saartay tilmaamo cusub",
    "Kani waa jumlad Soomaali ah oo loo isticmaalayo tijaabo",
    "Itoobiya waa dal ku yaalla Geeska Afrika",
    "Ardaydu waxay aadeen dugsiga oo sii wadeen waxbarashadooda",
    "Dowladda waxay ballan qaaday inay adeeg siiso dadweynaha",
]


@pytest.fixture(scope="module")
def identifier() -> LanguageIdentifier:
    return LanguageIdentifier.train(
        {
            "amh": AMHARIC_TEXTS,
            "tir": TIGRINYA_TEXTS,
            "gaz": OROMO_TEXTS,
            "som": SOMALI_TEXTS,
        },
        min_count=1,
    )


class TestScriptProfile:
    def test_amharic_is_dominantly_ethiopic(self) -> None:
        assert script_profile(AMHARIC_TEXTS[0]).dominant_script == "Ethi"

    def test_oromo_is_dominantly_latin(self) -> None:
        assert script_profile(OROMO_TEXTS[0]).dominant_script == "Latn"

    def test_a_script_check_cannot_separate_oromo_from_somali(self) -> None:
        """The reason 'Unicode script checks alone are insufficient' is literal."""
        assert (
            script_profile(OROMO_TEXTS[0]).dominant_script
            == script_profile(SOMALI_TEXTS[0]).dominant_script
        )

    def test_a_script_check_cannot_separate_amharic_from_tigrinya(self) -> None:
        assert (
            script_profile(AMHARIC_TEXTS[0]).dominant_script
            == script_profile(TIGRINYA_TEXTS[0]).dominant_script
        )

    def test_mixed_script_text_is_dominated_by_neither(self) -> None:
        profile = script_profile("ሰላም hello ሰላም hello")
        assert 0.0 < profile.ethiopic_fraction < 1.0
        assert profile.dominant_script == "mixed"

    def test_text_without_letters_has_no_dominant_script(self) -> None:
        assert script_profile("123 456 !!!").dominant_script == "none"


class TestNormalizationForLid:
    def test_digits_and_punctuation_do_not_carry_language_signal(self) -> None:
        assert normalize_for_lid("Nagaa, 2024!") == normalize_for_lid("Nagaa 2024")

    def test_case_is_folded(self) -> None:
        assert normalize_for_lid("NAGAA") == normalize_for_lid("nagaa")

    def test_whitespace_is_collapsed(self) -> None:
        assert normalize_for_lid("a    b") == normalize_for_lid("a b")


class TestNgrams:
    def test_word_boundaries_are_marked(self) -> None:
        """Word-initial and word-final sequences must be distinguishable."""
        grams = list(character_ngrams("ab", [2]))
        assert any(gram.endswith("b") and len(gram) == 2 for gram in grams)
        assert len(set(grams)) > 1

    def test_higher_orders_produce_longer_grams(self) -> None:
        assert max(len(g) for g in character_ngrams("abcdef", [1, 3])) == 3

    def test_empty_text_yields_nothing(self) -> None:
        assert list(character_ngrams("", [1, 2, 3])) == []


class TestDetection:
    @pytest.mark.parametrize("text", AMHARIC_TEXTS)
    def test_amharic_is_identified(self, identifier: LanguageIdentifier, text: str) -> None:
        assert identifier.detect(text).label == "amh"

    @pytest.mark.parametrize("text", OROMO_TEXTS)
    def test_oromo_is_identified(self, identifier: LanguageIdentifier, text: str) -> None:
        assert identifier.detect(text).label == "gaz"

    def test_somali_is_not_mistaken_for_oromo(self, identifier: LanguageIdentifier) -> None:
        """Mislabelling Somali as Oromo is the contamination we most fear."""
        assert identifier.detect(SOMALI_TEXTS[1]).label == "som"

    def test_tigrinya_is_not_mistaken_for_amharic(self, identifier: LanguageIdentifier) -> None:
        assert identifier.detect(TIGRINYA_TEXTS[1]).label == "tir"

    def test_the_detector_names_itself_in_every_result(
        self, identifier: LanguageIdentifier
    ) -> None:
        assert identifier.detect(OROMO_TEXTS[0]).detector == DETECTOR_NAME

    def test_confidence_is_a_probability(self, identifier: LanguageIdentifier) -> None:
        confidence = identifier.detect(OROMO_TEXTS[0]).confidence
        assert 0.0 <= confidence <= 1.0

    def test_text_too_short_to_judge_is_reported_unknown_not_guessed(
        self, identifier: LanguageIdentifier
    ) -> None:
        result = identifier.detect("a")
        assert result.label == UNKNOWN
        assert result.confidence == 0.0

    def test_empty_text_is_unknown(self, identifier: LanguageIdentifier) -> None:
        assert identifier.detect("   ").label == UNKNOWN

    def test_a_script_mismatch_cannot_be_overridden_by_the_model(
        self, identifier: LanguageIdentifier
    ) -> None:
        """Ethiopic text must never be labelled a Latin-script language."""
        assert identifier.detect(AMHARIC_TEXTS[0]).label in {"amh", "tir", UNKNOWN}


class TestShortSentences:
    def test_accuracy_degrades_as_text_is_truncated(self, identifier: LanguageIdentifier) -> None:
        """Measured, not assumed: short strings are where this method weakens."""
        full = sum(identifier.detect(t).label == "gaz" for t in OROMO_TEXTS)
        truncated = sum(identifier.detect(truncate_words(t, 1)).label == "gaz" for t in OROMO_TEXTS)
        assert truncated <= full

    def test_truncate_words_keeps_the_leading_tokens(self) -> None:
        assert truncate_words("one two three four", 2) == "one two"

    def test_truncating_past_the_end_returns_everything(self) -> None:
        assert truncate_words("one two", 99) == "one two"


class TestTrainingValidation:
    def test_a_language_with_no_examples_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no training text"):
            LanguageIdentifier.train({"amh": AMHARIC_TEXTS, "gaz": []})


class TestPersistence:
    def test_a_saved_model_detects_identically(
        self, identifier: LanguageIdentifier, tmp_path: Path
    ) -> None:
        path = tmp_path / "model.json"
        identifier.save(path)
        restored = LanguageIdentifier.load(path)
        for text in OROMO_TEXTS + AMHARIC_TEXTS + SOMALI_TEXTS:
            assert restored.detect(text).label == identifier.detect(text).label

    def test_confidences_survive_the_round_trip(
        self, identifier: LanguageIdentifier, tmp_path: Path
    ) -> None:
        path = tmp_path / "model.json"
        identifier.save(path)
        restored = LanguageIdentifier.load(path)
        assert restored.detect(OROMO_TEXTS[0]).confidence == pytest.approx(
            identifier.detect(OROMO_TEXTS[0]).confidence
        )


class TestConfusionMatrix:
    def test_a_perfect_matrix_scores_one(self) -> None:
        matrix = ConfusionMatrix(
            labels=("amh", "gaz"), counts={("amh", "amh"): 5, ("gaz", "gaz"): 5}
        )
        assert matrix.accuracy == pytest.approx(1.0)
        assert matrix.recall("gaz") == pytest.approx(1.0)
        assert matrix.precision("gaz") == pytest.approx(1.0)

    def test_precision_and_recall_differ_when_errors_are_one_sided(self) -> None:
        """Five Somali sentences called Oromo: gaz recall intact, precision hurt."""
        matrix = ConfusionMatrix(
            labels=("gaz", "som"),
            counts={("gaz", "gaz"): 10, ("som", "gaz"): 5, ("som", "som"): 5},
        )
        assert matrix.recall("gaz") == pytest.approx(1.0)
        assert matrix.precision("gaz") == pytest.approx(10 / 15)

    def test_confusions_are_reported_most_frequent_first(self) -> None:
        matrix = ConfusionMatrix(
            labels=("gaz", "som", "amh"),
            counts={("som", "gaz"): 5, ("amh", "gaz"): 2, ("gaz", "gaz"): 1},
        )
        confusions = matrix.confusions()
        assert confusions[0] == ("som", "gaz", 5)
        assert all(true != predicted for true, predicted, _ in confusions)

    def test_evaluate_counts_every_labelled_sentence(self, identifier: LanguageIdentifier) -> None:
        matrix = evaluate(identifier, {"gaz": OROMO_TEXTS, "som": SOMALI_TEXTS})
        assert sum(matrix.counts.values()) == len(OROMO_TEXTS) + len(SOMALI_TEXTS)
