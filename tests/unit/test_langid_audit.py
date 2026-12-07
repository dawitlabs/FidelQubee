"""Tests for the language-identification audit.

The audit exists to stop an accuracy figure from being read as more than it is,
so its own measurements have to be right about the two things easiest to get
wrong: which denominator a rate is divided by, and whether two sets of
sentences actually overlap.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from fidelqubee.audit import langid_audit
from fidelqubee.collection.langid import ConfusionMatrix


def matrix(counts: dict[tuple[str, str], int], labels: tuple[str, ...]) -> ConfusionMatrix:
    return ConfusionMatrix(labels=labels, counts=counts)


class TestConfusionRates:
    def test_a_rate_uses_the_support_of_its_true_label_not_the_whole_corpus(self) -> None:
        """The denominator the brief asks for by name.

        One Somali sentence read as Afaan Oromoo is 1/2100 of the Somali
        evidence, not 1/10500 of the evaluation set. The second number is five
        times smaller and describes nothing anyone asked about.
        """
        counts = {
            ("som", "som"): 2099,
            ("som", "gaz"): 1,
            ("gaz", "gaz"): 2100,
            ("amh", "amh"): 2100,
            ("tir", "tir"): 2100,
            ("eng", "eng"): 2100,
        }
        (rate,) = langid_audit.confusion_rates(matrix(counts, ("amh", "eng", "gaz", "som", "tir")))
        assert rate.true_label == "som"
        assert rate.predicted_label == "gaz"
        assert rate.support == 2100
        assert rate.rate == pytest.approx(1 / 2100)
        assert rate.rate != pytest.approx(1 / 10500)

    def test_rates_are_ordered_by_rate_not_by_raw_count(self) -> None:
        """A large count over a large support can matter less than a small one."""
        counts = {
            ("a", "b"): 10,
            ("a", "a"): 9990,
            ("c", "b"): 5,
            ("c", "c"): 15,
        }
        rates = langid_audit.confusion_rates(matrix(counts, ("a", "b", "c")))
        assert [(r.true_label, r.count) for r in rates] == [("c", 5), ("a", 10)]

    def test_a_clean_matrix_reports_no_confusions(self) -> None:
        assert langid_audit.confusion_rates(matrix({("a", "a"): 5}, ("a",))) == []


class TestMacroF1:
    def test_a_balanced_clean_matrix_scores_one_on_both_measures(self) -> None:
        counts = {("a", "a"): 10, ("b", "b"): 10}
        scores = langid_audit.macro_f1(matrix(counts, ("a", "b")))
        assert scores["macro_f1"] == 1.0
        assert scores["micro_accuracy"] == 1.0

    def test_macro_and_micro_diverge_when_the_classes_are_unbalanced(self) -> None:
        """The reason both are reported.

        A rare class failing completely barely moves accuracy and halves macro
        F1, so agreement between them is evidence the evaluation set really is
        balanced the way it is documented to be.
        """
        counts = {("a", "a"): 990, ("b", "a"): 10}
        scores = langid_audit.macro_f1(matrix(counts, ("a", "b")))
        assert scores["micro_accuracy"] == 0.99
        assert scores["macro_f1"] == pytest.approx(0.4975, abs=5e-4)


class TestFullMatrix:
    def test_abstention_is_its_own_column_rather_than_folded_into_wrong(self) -> None:
        """Declining to guess is the safe failure; merging it hides that."""
        counts = {("a", "a"): 8, ("a", "und"): 2, ("b", "a"): 1, ("b", "b"): 9}
        full = langid_audit.full_matrix(matrix(counts, ("a", "b")))
        assert full["predicted_labels"] == ["a", "b", "und"]
        rows = full["rows"]
        assert isinstance(rows, dict)
        assert rows["a"] == {"a": 8, "b": 0, "und": 2}
        assert rows["b"] == {"a": 1, "b": 9, "und": 0}

    def test_every_cell_is_present_so_a_zero_is_stated_not_missing(self) -> None:
        full = langid_audit.full_matrix(matrix({("a", "a"): 1, ("b", "b"): 1}, ("a", "b")))
        rows = full["rows"]
        assert isinstance(rows, dict)
        assert all(set(row) == {"a", "b"} for row in rows.values())


class TestOverlap:
    def test_identical_sets_overlap_completely(self) -> None:
        texts = [f"hima lakkoofsa {i} dha jedhe inni" for i in range(20)]
        result = langid_audit.overlap("gaz", texts, texts)
        assert result.exact == 20
        assert result.exact_rate == 1.0

    def test_disjoint_sets_do_not_overlap(self) -> None:
        result = langid_audit.overlap(
            "gaz",
            [f"hima lakkoofsa {i} dha" for i in range(20)],
            [f"barreeffama adda {i} ti" for i in range(20)],
        )
        assert result.exact == 0
        assert result.near_duplicate == 0

    def test_case_and_whitespace_cannot_hide_an_exact_match(self) -> None:
        """The cheapest way to understate leakage is to compare raw strings."""
        result = langid_audit.overlap("gaz", ["Kun hima dha"], ["  kun   HIMA dha  "])
        assert result.exact == 1

    def test_a_near_duplicate_is_counted_once_and_not_as_an_exact_match(self) -> None:
        original = "namoonni hedduu magaalaa Finfinnee keessatti argamaniiru guyyaa kaleessaa"
        edited = original + " dabalataan"
        result = langid_audit.overlap("gaz", [original], [edited])
        assert result.exact == 0
        assert result.near_duplicate == 1

    def test_an_exact_match_is_not_double_counted_as_a_near_duplicate(self) -> None:
        text = "namoonni hedduu magaalaa Finfinnee keessatti argamaniiru guyyaa kaleessaa"
        result = langid_audit.overlap("gaz", [text], [text])
        assert (result.exact, result.near_duplicate) == (1, 0)

    def test_the_threshold_travels_with_the_count(self) -> None:
        """A near-duplicate count is meaningless without the threshold that made it."""
        described = langid_audit.overlap("gaz", ["a"], ["a"], threshold=0.7).describe()
        assert described["near_duplicate_threshold"] == 0.7


class TestCorpusReuse:
    RAW: ClassVar[dict[str, str]] = {"kun hima dha": "train", "namni gaarii dha": "test"}
    NORMALIZED: ClassVar[dict[str, str]] = {"kun hima dha": "train"}

    def test_membership_is_decided_on_the_raw_side(self) -> None:
        result = langid_audit.corpus_reuse(
            "measured_on", "gaz", ["Kun hima dha", "Namni gaarii dha"], self.RAW, self.NORMALIZED
        )
        assert result.in_corpus == 2
        assert result.by_split == {"train": 1, "test": 1}

    def test_the_normalized_match_is_counted_separately_and_is_smaller(self) -> None:
        """The artifact this field exists to expose.

        Comparing acquired strings against normalized corpus text answers "was
        this sentence left unchanged by the normalizer", not "is this sentence
        in the corpus". Reporting the second while measuring the first produced
        a 62%-against-28% asymmetry between the two languages that was purely an
        artifact of how much each normalizer rewrites.
        """
        result = langid_audit.corpus_reuse(
            "measured_on", "gaz", ["Kun hima dha", "Namni gaarii dha"], self.RAW, self.NORMALIZED
        )
        assert result.matching_normalized_side == 1
        assert result.matching_normalized_side < result.in_corpus
        assert result.describe()["matched_on"] == ("the raw acquired side, not the normalized side")

    def test_a_sentence_absent_from_the_corpus_is_not_counted(self) -> None:
        result = langid_audit.corpus_reuse(
            "fitted_on", "gaz", ["jecha kan hin jiru"], self.RAW, self.NORMALIZED
        )
        assert result.in_corpus == 0
        assert result.rate == 0.0

    def test_the_split_breakdown_is_what_makes_the_consequence_readable(self) -> None:
        """Measured: all 2,045 evaluation sentences found sit in the test split.

        An accuracy measured there is an accuracy on the project's own held-out
        set, which is a different claim from accuracy on new acquisitions.
        """
        result = langid_audit.corpus_reuse(
            "measured_on", "gaz", ["Namni gaarii dha"], self.RAW, self.NORMALIZED
        )
        assert result.by_split == {"test": 1}
