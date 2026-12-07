"""Tests for the human annotation programme.

Two things here are worth more than the rest. The agreement arithmetic, because
a wrong kappa is a number nobody can sanity-check by eye and it would be
reported as evidence about the corpus. And the prohibitions, because the single
worst thing this project could do is present a generated judgement as a native
speaker's.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from fidelqubee.collection.schema import LidResult, ParallelRecord, Split
from fidelqubee.quality import annotation
from fidelqubee.quality.annotation import Field, Scale
from tests.factories import MakeRecord

SEMANTIC = next(f for f in annotation.RUBRIC if f.name == "semantic_equivalence")
NEGATION = next(f for f in annotation.RUBRIC if f.name == "negation_preserved")


class TestRubric:
    def test_every_scored_field_defines_all_of_its_levels(self) -> None:
        """A level without a definition is not a rubric level.

        Two reviewers will read an undefined "3" differently, and their
        disagreement gets measured as a property of the corpus rather than of
        the instructions.
        """
        for field in annotation.RUBRIC:
            if field.scale is Scale.FREE_TEXT:
                continue
            assert field.levels, f"{field.name} has no defined levels"
            for value, meaning in field.levels:
                assert value and meaning.strip(), f"{field.name}:{value} undefined"

    def test_every_field_asks_a_question(self) -> None:
        assert all(field.question.strip().endswith(("?", ".")) for field in annotation.RUBRIC)

    def test_the_brief_s_required_fields_are_all_present(self) -> None:
        names = {field.name for field in annotation.RUBRIC}
        assert {
            "amharic_is_amharic",
            "oromo_is_oromo",
            "semantic_equivalence",
            "fluency",
            "grammar",
            "morphology_correct",
            "negation_preserved",
            "entities_preserved",
            "dialect_observation",
            "accept",
            "suggested_correction",
            "reviewer_confidence",
        } <= names

    def test_uncertainty_is_an_allowed_answer_on_the_judgement_fields(self) -> None:
        """Forcing a yes or no manufactures data where a reviewer had none."""
        for name in ("morphology_correct", "dialect_observation"):
            field = next(f for f in annotation.RUBRIC if f.name == name)
            assert "unsure" in {value for value, _ in field.levels}

    def test_the_ordinal_scales_run_from_worst_to_best(self) -> None:
        """Weighted kappa and the adjudication tolerance both rely on the order."""
        values = [value for value, _ in SEMANTIC.levels]
        assert values == ["1", "2", "3", "4", "5"]


class TestWorksheetShipsEmpty:
    def test_every_judgement_field_is_a_worksheet_column(self) -> None:
        for field in annotation.RUBRIC:
            assert field.name in annotation.WORKSHEET_COLUMNS

    def test_a_built_row_carries_no_judgement(self, make_record: MakeRecord) -> None:
        """The prohibition that matters most, enforced by the row's own shape.

        annotation.Row has no judgement attributes at all, so there is nowhere
        for a generated answer to be written.
        """
        record = make_record("ሰላም", "nagaa")
        rows = annotation.build_rows(
            {record.pair_id: record},
            [
                annotation.SampleFrame(
                    frame="random",
                    purpose="",
                    pair_ids=(record.pair_id,),
                    strata_covered=1,
                    strata_available=1,
                    supports_rate_estimation=True,
                )
            ],
            {record.pair_id: "s"},
            ["reviewer_a", "reviewer_b"],
        )
        assert all(not hasattr(row, field.name) for row in rows for field in annotation.RUBRIC)

    def test_automatic_flags_are_not_shown_to_the_reviewer(self) -> None:
        """Deliberately dropped from the Round 02 worksheet.

        Phase D measured this project's lexical signals at AUC 0.487 against a
        flipped negation, below chance. Showing a reviewer that verdict anchors
        them to a signal that is wrong exactly where their judgement is needed.
        """
        assert "automatic_flags" not in annotation.WORKSHEET_COLUMNS


class TestReviewerAssignment:
    def test_each_pair_goes_to_every_reviewer(self, make_record: MakeRecord) -> None:
        """Agreement cannot be computed on rows only one person saw."""
        records = {r.pair_id: r for r in [make_record("ሰላም", "nagaa"), make_record("ጤና", "fayyaa")]}
        frame = annotation.SampleFrame(
            frame="random",
            purpose="",
            pair_ids=tuple(records),
            strata_covered=1,
            strata_available=1,
            supports_rate_estimation=True,
        )
        rows = annotation.build_rows(
            records, [frame], dict.fromkeys(records, "s"), ["reviewer_a", "reviewer_b"]
        )
        assert len(rows) == 4
        for pair_id in records:
            assigned = {row.reviewer_id for row in rows if row.pair_id == pair_id}
            assert assigned == {"reviewer_a", "reviewer_b"}

    def test_a_single_reviewer_is_refused(self, make_record: MakeRecord) -> None:
        record = make_record("ሰላም", "nagaa")
        with pytest.raises(ValueError, match="at least two reviewers"):
            annotation.build_rows(
                {record.pair_id: record},
                [],
                {record.pair_id: "s"},
                ["reviewer_a"],
            )


class TestStratification:
    @staticmethod
    def record(
        make_record: MakeRecord, *, lid_am: str | None = None, lid_om: str | None = None
    ) -> ParallelRecord:
        return make_record("ሰላም ዓለም ነው", "nagaa addunyaa", lid_am=lid_am, lid_om=lid_om)

    def test_an_alignment_concern_changes_the_stratum(self, make_record: MakeRecord) -> None:
        record = self.record(make_record)
        clean = annotation.describe_stratum(record, concerns={}, normalization_changed={})
        flagged = annotation.describe_stratum(
            record,
            concerns={record.pair_id: ["low_lexical_alignment"]},
            normalization_changed={},
        )
        assert clean.alignment == "clean"
        assert flagged.alignment == "concern"

    def test_a_weak_language_identification_score_marks_the_row_uncertain(
        self, make_record: MakeRecord
    ) -> None:
        """Sampling must reach the rows the classifier was least sure about.

        The weakest of the two sides decides, so a pair the classifier was sure
        about in Amharic and unsure about in Afaan Oromoo still counts as
        uncertain. Built with replace rather than the factory, which applies one
        confidence to both sides and so cannot express the asymmetry.
        """
        record = replace(
            self.record(make_record, lid_am="amh", lid_om="gaz"),
            lid_om=LidResult(label="gaz", confidence=0.55, detector="test"),
        )
        stratum = annotation.describe_stratum(record, concerns={}, normalization_changed={})
        assert stratum.lid_confidence == "uncertain"

    def test_two_confident_sides_are_stratified_as_confident(self, make_record: MakeRecord) -> None:
        record = self.record(make_record, lid_am="amh", lid_om="gaz")
        stratum = annotation.describe_stratum(record, concerns={}, normalization_changed={})
        assert stratum.lid_confidence == "confident"

    def test_normalization_having_changed_the_text_is_its_own_dimension(
        self, make_record: MakeRecord
    ) -> None:
        record = self.record(make_record)
        stratum = annotation.describe_stratum(
            record, concerns={}, normalization_changed={record.pair_id: True}
        )
        assert stratum.normalization == "changed"

    def test_dialect_uncertainty_is_unlabelled_for_every_row(self, make_record: MakeRecord) -> None:
        """An honest constant. No source in this corpus carries a dialect label.

        Kept as a dimension rather than dropped, so the gap is recorded and the
        sampling starts spreading across it the moment a label exists.
        """
        stratum = annotation.describe_stratum(
            self.record(make_record), concerns={}, normalization_changed={}
        )
        assert stratum.dialect_uncertainty == "unlabelled"

    def test_the_stratum_key_carries_all_seven_dimensions(self, make_record: MakeRecord) -> None:
        key = annotation.describe_stratum(
            self.record(make_record), concerns={}, normalization_changed={}
        ).key()
        assert len(key.split("|")) == 7


class TestFramesStaySeparate:
    @pytest.fixture
    def corpus(self, make_record: MakeRecord) -> list[ParallelRecord]:
        return [make_record(f"ሰላም {i}", f"nagaa {i}", split=Split.TRAIN) for i in range(40)]

    def test_the_difficult_frame_never_reuses_a_random_row(
        self, corpus: list[ParallelRecord]
    ) -> None:
        """Pooling them would give a biased sample the authority of a fair one."""
        strata = {record.pair_id: "s" for record in corpus}
        difficulty = {record.pair_id: ["low_lexical_alignment"] for record in corpus}
        random_frame = annotation.draw_random_frame(corpus, strata, 10)
        difficult = annotation.draw_difficult_frame(
            corpus, strata, difficulty, 10, exclude=random_frame.pair_ids
        )
        assert not set(random_frame.pair_ids) & set(difficult.pair_ids)

    def test_only_the_random_frame_claims_to_support_a_rate(
        self, corpus: list[ParallelRecord]
    ) -> None:
        strata = {record.pair_id: "s" for record in corpus}
        difficulty = {record.pair_id: ["x"] for record in corpus}
        assert annotation.draw_random_frame(corpus, strata, 5).supports_rate_estimation
        assert not annotation.draw_difficult_frame(
            corpus, strata, difficulty, 5
        ).supports_rate_estimation

    def test_the_random_frame_reaches_every_stratum_before_repeating_one(
        self, make_record: MakeRecord
    ) -> None:
        records = [make_record(f"ሰላም {i}", f"nagaa {i}") for i in range(30)]
        strata = {record.pair_id: f"s{index % 3}" for index, record in enumerate(records)}
        frame = annotation.draw_random_frame(records, strata, 3)
        assert len({strata[pair_id] for pair_id in frame.pair_ids}) == 3

    def test_the_difficult_frame_takes_the_most_suspect_rows_first(
        self, make_record: MakeRecord
    ) -> None:
        records = [make_record(f"ሰላም {i}", f"nagaa {i}") for i in range(3)]
        strata = {record.pair_id: "s" for record in records}
        difficulty = {
            records[0].pair_id: ["one"],
            records[1].pair_id: ["one", "two", "three"],
            records[2].pair_id: ["one", "two"],
        }
        frame = annotation.draw_difficult_frame(records, strata, difficulty, 2)
        assert frame.pair_ids == (records[1].pair_id, records[2].pair_id)

    def test_a_row_with_no_recorded_difficulty_is_not_drawn_as_difficult(
        self, corpus: list[ParallelRecord]
    ) -> None:
        strata = {record.pair_id: "s" for record in corpus}
        assert annotation.draw_difficult_frame(corpus, strata, {}, 10).pair_ids == ()

    def test_both_frames_are_deterministic(self, corpus: list[ParallelRecord]) -> None:
        strata = {record.pair_id: "s" for record in corpus}
        difficulty = {record.pair_id: ["x"] for record in corpus}
        assert (
            annotation.draw_random_frame(corpus, strata, 8).pair_ids
            == annotation.draw_random_frame(corpus, strata, 8).pair_ids
        )
        assert (
            annotation.draw_difficult_frame(corpus, strata, difficulty, 8).pair_ids
            == annotation.draw_difficult_frame(corpus, strata, difficulty, 8).pair_ids
        )


class TestAgreement:
    def test_perfect_agreement_with_variance_gives_kappa_one(self) -> None:
        answers = {"a": "5", "b": "1", "c": "3"}
        result = annotation.agreement(SEMANTIC, answers, dict(answers))
        assert result.kappa == pytest.approx(1.0)
        assert result.observed_agreement == pytest.approx(1.0)

    def test_kappa_is_undefined_when_neither_reviewer_varies(self) -> None:
        """The division-by-zero case, and the reason it is not reported as a number.

        Zero would read as total disagreement between two people who agreed on
        everything; one would claim a chance-corrected result from no variance.
        """
        answers = {"a": "5", "b": "5", "c": "5"}
        result = annotation.agreement(SEMANTIC, answers, dict(answers))
        assert result.kappa is None
        assert result.kappa_undefined_reason is not None
        assert result.observed_agreement == pytest.approx(1.0)

    def test_an_ordinal_near_miss_counts_as_partial_agreement(self) -> None:
        """Quadratic weighting: 4 against 5 is a near miss, 1 against 5 is not.

        Treating a five-point scale as unordered categories reports two
        reviewers who nearly agree as two who do not.
        """
        near = annotation.agreement(SEMANTIC, {"a": "5", "b": "1"}, {"a": "4", "b": "1"})
        far = annotation.agreement(SEMANTIC, {"a": "5", "b": "1"}, {"a": "1", "b": "1"})
        assert near.observed_agreement > far.observed_agreement

    def test_categorical_fields_get_no_credit_for_adjacency(self) -> None:
        """There is no distance between `lost` and `scope_changed`."""
        result = annotation.agreement(
            NEGATION,
            {"a": "preserved", "b": "lost"},
            {"a": "lost", "b": "lost"},
        )
        assert result.observed_agreement == pytest.approx(0.5)

    def test_systematic_disagreement_gives_a_negative_kappa(self) -> None:
        result = annotation.agreement(
            NEGATION,
            {"a": "preserved", "b": "lost", "c": "preserved", "d": "lost"},
            {"a": "lost", "b": "preserved", "c": "lost", "d": "preserved"},
        )
        assert result.kappa is not None
        assert result.kappa < 0.0

    def test_only_rows_both_reviewers_answered_are_compared(self) -> None:
        result = annotation.agreement(SEMANTIC, {"a": "5", "b": "4"}, {"a": "5"})
        assert result.pairs_compared == 1

    def test_no_shared_rows_reports_undefined_rather_than_zero(self) -> None:
        result = annotation.agreement(SEMANTIC, {"a": "5"}, {"b": "4"})
        assert result.pairs_compared == 0
        assert result.kappa is None

    def test_an_unexpected_label_is_treated_as_full_disagreement(self) -> None:
        """A typo in a worksheet must not be scored as a near miss."""
        result = annotation.agreement(SEMANTIC, {"a": "5"}, {"a": "excellent"})
        assert result.observed_agreement == pytest.approx(0.0)


class TestAdjudication:
    def test_a_one_step_ordinal_difference_is_not_sent_to_adjudication(self) -> None:
        """A 4 against a 5 on a subjective scale is not a dispute about the sentence."""
        result = annotation.needs_adjudication(SEMANTIC, {"a": "4"}, {"a": "5"})
        assert result.disagreements == ()

    def test_a_two_step_ordinal_difference_is_sent(self) -> None:
        result = annotation.needs_adjudication(SEMANTIC, {"a": "3"}, {"a": "5"})
        assert result.disagreements == ("a",)

    def test_any_categorical_difference_is_sent(self) -> None:
        result = annotation.needs_adjudication(NEGATION, {"a": "preserved"}, {"a": "scope_changed"})
        assert result.disagreements == ("a",)

    def test_agreement_needs_no_adjudication(self) -> None:
        assert annotation.needs_adjudication(NEGATION, {"a": "lost"}, {"a": "lost"}) == (
            annotation.Adjudication(field="negation_preserved", disagreements=())
        )


class TestProgrammeStatus:
    def test_the_blocker_stays_open_with_no_returned_rows(self) -> None:
        """Preparing a worksheet is not validation, and must never read as it."""
        status = annotation.programme_status(
            rows_written=360, rows_returned=0, reviewers_recruited=0
        )
        assert status["human_validation_complete"] is False
        assert status["blocker_open"] is True
        assert "No bilingual reviewer has read any row" in str(status["blocker"])

    def test_one_reviewer_is_not_enough_to_close_it(self) -> None:
        status = annotation.programme_status(
            rows_written=360, rows_returned=360, reviewers_recruited=1
        )
        assert status["human_validation_complete"] is False

    def test_two_reviewers_and_returned_rows_close_it(self) -> None:
        status = annotation.programme_status(
            rows_written=360, rows_returned=360, reviewers_recruited=2
        )
        assert status["human_validation_complete"] is True
        assert status["blocker"] == "none"

    def test_recruiting_reviewers_is_recorded_as_the_owner_s_responsibility(self) -> None:
        status = annotation.programme_status(rows_written=0, rows_returned=0, reviewers_recruited=0)
        assert "owner's task" in str(status["responsibility"])


class TestFieldDescription:
    def test_a_field_describes_its_levels_for_the_instructions_document(self) -> None:
        described = Field(
            name="x",
            question="Is it?",
            scale=Scale.CATEGORICAL,
            levels=(("yes", "It is."),),
        ).describe()
        assert described["levels"] == [{"value": "yes", "means": "It is."}]
