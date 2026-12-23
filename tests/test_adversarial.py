"""Hostile inputs against the real code paths.

Every case here is something that would produce a wrong number rather than an
error if the guard were missing: a misordered prediction file, a benchmark whose
content changed under a resumed run, a language code that is almost right, a
source that silently exceeds the input limit. The point is not that the code
handles garbage; it is that the failure modes which *look like valid results*
are refused.

No model is loaded. These are the pure paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from fidelqubee.evaluation import baselines, metrics
from fidelqubee.evaluation.metrics import MetricError
from fidelqubee.evaluation.runner import (
    Benchmark,
    BenchmarkError,
    Example,
    align,
    configuration_hash,
    existing_predictions,
    load_benchmark,
    subset,
)
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    FULL_PRECISION,
    GAZ_TO_AMH,
    INT8,
    RAW,
    DirectionError,
    GenerationSettings,
    TranslationSession,
    direction,
)
from fidelqubee.tokenization.pretrained import PUBLISHED_LANGUAGE_IDS


def _example(index: int, direction_name: str = AMH_TO_GAZ.name) -> Example:
    """A fixture row whose reference is long enough for BLEU to be meaningful.

    Two-word strings have no 4-grams, so BLEU on them is 0 whatever the
    hypothesis, and a `reference` control test over them would pass for the
    wrong reason.
    """
    return Example(
        example_id=f"e{index}",
        source=f"የ{index} ላይ የሚነገሩ ቅንቅዎች ብዛት ከሰማንያ በላይ ነው።",
        reference=(f"Afaanota {index} Itoophiyaa keessatti dubbataman saddeetamaa ol ta'an jiru."),
        direction_name=direction_name,
        benchmark="fixture",
        split="dev",
    )


def _benchmark(count: int) -> Benchmark:
    return Benchmark(
        name="fixture",
        split="dev",
        direction=AMH_TO_GAZ,
        examples=tuple(_example(i) for i in range(count)),
        content_sha256="0" * 64,
        source_path="memory",
    )


class TestMisalignedPredictions:
    """The failure that produces a plausible wrong score instead of an error."""

    def test_predictions_in_the_wrong_order_still_align_correctly(self) -> None:
        """Alignment is keyed by identifier, so file order cannot shift it."""
        bench = _benchmark(5)
        by_id = {e.example_id: e.reference for e in bench.examples}
        shuffled: dict[str, dict[str, object]] = {
            f"e{i}": {"output": by_id[f"e{i}"]} for i in (3, 0, 4, 1, 2)
        }
        hypotheses, references = align(bench, shuffled)
        assert hypotheses == references

    def test_a_positionally_aligned_score_would_have_been_wrong(self) -> None:
        """Proves the ordering above is load-bearing and not incidental.

        Scoring the same records in file order rather than by identifier gives a
        different, lower number. That gap is what identifier keying prevents.
        """
        bench = _benchmark(5)
        by_id = {e.example_id: e.reference for e in bench.examples}
        records: list[dict[str, object]] = [
            {"example_id": f"e{i}", "output": by_id[f"e{i}"]} for i in (3, 0, 4, 1, 2)
        ]
        by_identifier = align(bench, {str(r["example_id"]): r for r in records})
        positional = ([str(r["output"]) for r in records], [e.reference for e in bench.examples])

        keyed = metrics.score(
            list(by_identifier[0]),
            list(by_identifier[1]),
            direction=AMH_TO_GAZ.name,
            benchmark="fixture",
            split="dev",
        )
        naive = metrics.score(
            positional[0],
            positional[1],
            direction=AMH_TO_GAZ.name,
            benchmark="fixture",
            split="dev",
        )
        assert keyed.by_name("chrF++").score == pytest.approx(100.0)
        assert naive.by_name("chrF++").score < keyed.by_name("chrF++").score

    def test_a_prediction_for_an_unknown_identifier_is_refused(self) -> None:
        bench = _benchmark(3)
        with pytest.raises(BenchmarkError):
            align(bench, {"e0": {"output": "a"}, "not-in-the-benchmark": {"output": "b"}})

    def test_a_missing_prediction_is_refused_rather_than_scored_as_empty(self) -> None:
        """Scoring a gap as an empty string would quietly lower the score."""
        bench = _benchmark(3)
        with pytest.raises(BenchmarkError):
            align(bench, {"e0": {"output": "a"}, "e2": {"output": "c"}})


class TestResumption:
    """A resumed run must not mix results from two different configurations."""

    def test_a_truncated_final_line_is_dropped_not_half_read(self, tmp_path: Path) -> None:
        """A kill mid-write leaves a partial JSON line; it must not be trusted."""
        path = tmp_path / "predictions.jsonl"
        good = json.dumps({"example_id": "e0", "output": "fine"})
        path.write_text(f"{good}\n" + '{"example_id": "e1", "out', encoding="utf-8")
        recovered = existing_predictions(path)
        assert set(recovered) == {"e0"}

    def test_a_subset_is_rehashed_so_it_cannot_claim_the_split_identity(self) -> None:
        """A partial run's content hash must differ from the full split's."""
        bench = _benchmark(10)
        partial = subset(bench, {f"e{i}": {"output": "x"} for i in range(4)})
        assert len(partial.examples) == 4
        assert partial.content_sha256 != bench.content_sha256


class TestDirectionAndLanguageCodes:
    """Language codes that are almost right are the dangerous ones."""

    def test_the_two_directions_are_not_interchangeable(self) -> None:
        assert AMH_TO_GAZ.source != GAZ_TO_AMH.source
        assert AMH_TO_GAZ.target != GAZ_TO_AMH.target
        assert direction(AMH_TO_GAZ.name) is AMH_TO_GAZ
        assert direction(GAZ_TO_AMH.name) is GAZ_TO_AMH

    def test_a_same_language_direction_is_refused(self) -> None:
        with pytest.raises(DirectionError):
            direction("amh_Ethi->amh_Ethi")

    @pytest.mark.parametrize(
        "name",
        [
            "amh_Ethi->orm_Latn",
            "amh_Ethi->gaz_latn",
            "amh->gaz_Latn",
            "eng_Latn->gaz_Latn",
            "amh_Ethi->ory_Orya",
            "apc_Arab->gaz_Latn",
            "amh_Ethi-gaz_Latn",
            "gaz_Latn->amh_Ethi->gaz_Latn",
            "",
        ],
    )
    def test_a_plausible_but_unsupported_name_is_refused(self, name: str) -> None:
        """`orm_Latn`, `gaz_latn` and the two shifted neighbours all look right.

        `eng_Latn->gaz_Latn` is the one the checkpoint would happily serve, and
        is refused because this project has no English pivot.
        """
        with pytest.raises(DirectionError):
            direction(name)

    def test_the_shifted_neighbours_are_real_languages_and_not_ours(self) -> None:
        """Why an off-by-one in the id table cannot raise on its own.

        256010 and 256136 are valid codes for other languages, so the model
        answers them. Only a table of published ids catches the shift.
        """
        assert PUBLISHED_LANGUAGE_IDS["amh_Ethi"] == 256_009
        assert PUBLISHED_LANGUAGE_IDS["gaz_Latn"] == 256_135
        assert 256_010 not in PUBLISHED_LANGUAGE_IDS.values()
        assert 256_136 not in PUBLISHED_LANGUAGE_IDS.values()


class TestMetricsUnderAdversarialInput:
    def test_an_empty_hypothesis_set_is_refused(self) -> None:
        with pytest.raises(MetricError):
            metrics.score([], [], direction=AMH_TO_GAZ.name, benchmark="f", split="dev")

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(MetricError):
            metrics.score(["a"], ["a", "b"], direction=AMH_TO_GAZ.name, benchmark="f", split="dev")

    def test_whitespace_only_output_does_not_score_as_a_translation(self) -> None:
        result = metrics.score(
            ["   ", "\t"],
            ["Nagaa jirtaa?", "Baayee gaarii dha."],
            direction=AMH_TO_GAZ.name,
            benchmark="f",
            split="dev",
        )
        assert result.by_name("chrF++").score < 1.0

    def test_a_single_long_repetition_cannot_win_on_recall(self) -> None:
        """Flooding one hypothesis with reference words must not score well."""
        reference = "Nagaa jirtaa? Baayee gaarii dha."
        flooded = " ".join(["Nagaa jirtaa Baayee gaarii dha"] * 20)
        result = metrics.score(
            [flooded], [reference], direction=AMH_TO_GAZ.name, benchmark="f", split="dev"
        )
        assert result.by_name("BLEU").score < 50.0

    def test_the_reference_control_is_exactly_one_hundred(self) -> None:
        """If this drifts, the scoring path has become lossy."""
        bench = _benchmark(20)
        references = [e.reference for e in bench.examples]
        control = next(b for b in baselines.build_all(bench) if b.name == "reference")
        result = metrics.score(
            list(control.hypotheses),
            references,
            direction=AMH_TO_GAZ.name,
            benchmark="fixture",
            split="dev",
        )
        assert result.by_name("BLEU").score == pytest.approx(100.0)
        assert result.by_name("chrF++").score == pytest.approx(100.0)

    def test_the_shuffle_control_never_leaves_a_sentence_on_its_own_reference(self) -> None:
        """A random shuffle can fix a sentence in place; rotation cannot."""
        bench = _benchmark(50)
        control = next(b for b in baselines.build_all(bench) if b.name == "shuffled_reference")
        for hypothesis, example in zip(control.hypotheses, bench.examples, strict=True):
            assert hypothesis != example.reference


class TestBenchmarkProtection:
    def test_the_benchmark_file_is_never_written_by_the_loader(self) -> None:
        path = Path("data/benchmarks/flores200.jsonl")
        if not path.exists():
            pytest.skip("benchmark not present")
        before = path.stat().st_mtime_ns
        load_benchmark(path, direction=AMH_TO_GAZ, split="dev", limit=5)
        assert path.stat().st_mtime_ns == before

    def test_an_unknown_split_is_refused(self) -> None:
        path = Path("data/benchmarks/flores200.jsonl")
        if not path.exists():
            pytest.skip("benchmark not present")
        with pytest.raises(BenchmarkError):
            load_benchmark(path, direction=AMH_TO_GAZ, split="train")

    def test_dev_and_devtest_do_not_share_a_single_example(self) -> None:
        """Measured, not assumed: the whole protocol rests on this."""
        path = Path("data/benchmarks/flores200.jsonl")
        if not path.exists():
            pytest.skip("benchmark not present")
        dev = load_benchmark(path, direction=AMH_TO_GAZ, split="dev")
        devtest = load_benchmark(path, direction=AMH_TO_GAZ, split="devtest")
        assert dev.examples and devtest.examples
        assert not {e.example_id for e in dev.examples} & {e.example_id for e in devtest.examples}
        assert not {e.source for e in dev.examples} & {e.source for e in devtest.examples}


class TestConfigurationIdentity:
    """A resumed run must not append results from different settings.

    `configuration_hash` is the only thing preventing that, and it reads five
    things off the session plus the benchmark's content hash. The stand-in below
    supplies exactly those, so these tests exercise the hashing rather than the
    model loading.
    """

    @staticmethod
    def _session(
        *,
        beams: int = 4,
        revision: str = "f8d333a",
        preparation: str = "conservative",
        adapter: str | None = None,
        weights: str = FULL_PRECISION,
    ) -> TranslationSession:
        stand_in = SimpleNamespace(
            artifacts=SimpleNamespace(
                repo_id="facebook/nllb-200-distilled-600M", revision=revision
            ),
            settings=GenerationSettings(num_beams=beams),
            preparation=CONSERVATIVE if preparation == "conservative" else RAW,
            adapter=adapter,
            weights=weights,
        )
        # configuration_hash reads five attributes and calls no method of the
        # real class, so a structural stand-in is the narrower test subject: a
        # real session would require the 2.4 GB checkpoint to test a hash.
        # `adapter` joined the hash in Round 06: without it the pretrained model
        # and an adapted one hash identically over the same benchmark, and a
        # resumed adapted run would accept the baseline's predictions as its own.
        return cast("TranslationSession", stand_in)

    def test_the_same_configuration_hashes_identically(self) -> None:
        bench = _benchmark(4)
        assert configuration_hash(self._session(), bench) == configuration_hash(
            self._session(), bench
        )

    def test_a_different_adapter_changes_the_hash(self) -> None:
        # Round 06. Without the adapter in the hash, a resumed adapted run
        # accepts the pretrained model's predictions as its own, because every
        # other field is identical by construction.
        bench = _benchmark(4)
        assert configuration_hash(self._session(adapter=None), bench) != configuration_hash(
            self._session(adapter="experiments/run-a/adapter"), bench
        )
        assert configuration_hash(
            self._session(adapter="experiments/run-a/adapter"), bench
        ) != configuration_hash(self._session(adapter="experiments/run-b/adapter"), bench)

    def test_quantized_weights_change_the_hash(self) -> None:
        # The translator's int8 weights compute different numbers, so their
        # predictions must never resume into a full-precision file.
        bench = _benchmark(4)
        assert configuration_hash(self._session(weights=INT8), bench) != configuration_hash(
            self._session(), bench
        )

    def test_a_different_beam_count_changes_the_hash(self) -> None:
        bench = _benchmark(4)
        assert configuration_hash(self._session(beams=4), bench) != configuration_hash(
            self._session(beams=2), bench
        )

    def test_a_different_preparation_changes_the_hash(self) -> None:
        bench = _benchmark(4)
        assert configuration_hash(
            self._session(preparation="conservative"), bench
        ) != configuration_hash(self._session(preparation="raw"), bench)

    def test_a_different_model_revision_changes_the_hash(self) -> None:
        bench = _benchmark(4)
        assert configuration_hash(self._session(revision="f8d333a"), bench) != (
            configuration_hash(self._session(revision="deadbee"), bench)
        )

    def test_a_different_benchmark_content_changes_the_hash(self) -> None:
        """The case that matters most: same settings, edited references."""
        session = self._session()
        original = _benchmark(4)
        edited = Benchmark(
            name=original.name,
            split=original.split,
            direction=original.direction,
            examples=original.examples,
            content_sha256="1" * 64,
            source_path=original.source_path,
        )
        assert configuration_hash(session, original) != configuration_hash(session, edited)

    def test_a_different_direction_changes_the_hash(self) -> None:
        session = self._session()
        forward = _benchmark(4)
        backward = Benchmark(
            name=forward.name,
            split=forward.split,
            direction=GAZ_TO_AMH,
            examples=forward.examples,
            content_sha256=forward.content_sha256,
            source_path=forward.source_path,
        )
        assert configuration_hash(session, forward) != configuration_hash(session, backward)
