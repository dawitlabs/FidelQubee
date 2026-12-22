"""The automatic error detectors, on strings whose correct verdict is known.

These are pure functions over text, so every case here is deterministic and
needs no model. The cases that matter are the ones a weaker detector gets wrong:
phrase cycling with no adjacent repeats, and legitimate script mixing.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

from fidelqubee.evaluation.runner import Benchmark, Example
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH

ROOT = Path(__file__).resolve().parents[1]

# The real output the checkpoint produced for ``ሰላም ነህ?`` at beam 4.
CYCLED = (
    "Nagaa kan qabdu si'a ta'u, nagaa kan qabdu si'a ta'u, nagaa kan qabdu "
    "si'a ta'u, nagaa kan qabdu si'a ta"
)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "pipeline" / "05_eval" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


inventory = _load("error_inventory")


def test_phrase_cycling_is_caught_where_adjacent_repetition_is_not() -> None:
    """The real failure mode, and the reason the cycle detector exists."""
    assert inventory.longest_adjacent_run(CYCLED) == 1
    repeats, phrase = inventory.worst_cycle(CYCLED)
    assert repeats == 3
    assert "nagaa kan qabdu" in phrase


def test_clean_text_has_no_cycle() -> None:
    assert inventory.worst_cycle("Nagaa jirtaa? Baayee gaarii dha.") == (1, "")


def test_two_consecutive_repeats_are_allowed() -> None:
    """Parallelism and lists occur in real text; three in one sentence do not."""
    twice = "gaarii dha gaarii dha"
    assert inventory.worst_cycle(twice)[0] <= inventory.MAX_ACCEPTABLE_CYCLE


def test_adjacent_repetition_is_caught_when_it_happens() -> None:
    assert inventory.longest_adjacent_run("mana mana mana mana koo") == 4


def test_script_share_allows_legitimate_mixing() -> None:
    """A correct Amharic translation carries Latin acronyms and proper names."""
    mostly_amharic = "የ WHO ሪፖርት ዛሬ ወጣ"
    share = inventory.script_share(mostly_amharic, ethiopic=True)
    assert share > inventory.MINIMUM_TARGET_SCRIPT_SHARE


def test_script_share_catches_the_wrong_language() -> None:
    assert inventory.script_share("Are You Peaceful?", ethiopic=True) == 0.0
    assert inventory.script_share("ଶାନ୍ତି କଣ", ethiopic=True) == 0.0
    assert inventory.script_share("Nagaa jirtaa", ethiopic=False) == 1.0


def test_script_share_of_textless_output_is_zero_not_one() -> None:
    """``123 !!!`` must not count as perfectly in the target script."""
    assert inventory.script_share("123 !!!", ethiopic=True) == 0.0


def test_negation_markers_are_detected_on_the_forms_they_list() -> None:
    assert inventory.has_negation("አልመጣም።", amharic=True)
    assert not inventory.has_negation("እመጣለሁ።", amharic=True)
    assert inventory.has_negation("Ani hin dhufu.", amharic=False)
    assert not inventory.has_negation("Ani dhufa.", amharic=False)


def test_the_amharic_marker_list_misses_real_negations_from_the_model() -> None:
    """Why `negation_change` was withdrawn, pinned with the real outputs.

    All three are negations the checkpoint actually produced on devtest, and all
    three are invisible to marker matching. A detector built on this list
    reported each as a dropped negation.
    """
    missed = ("እንዳይጨምር", "ካልቻልክ", "እንዳላስተዋሉ")
    for form in missed:
        assert not inventory.has_negation(form, amharic=True), form


def test_no_detector_claims_a_negation_changed() -> None:
    findings = inventory.inspect(
        _example("Ani hin dhufu.", "አልመጣም።", GAZ_TO_AMH.name),
        {"output": "እንዳይመጣ ተጠንቀቅ።"},
    )
    assert not [f for f in findings if f.category == "negation_change"]
    assert "negation_change" in inventory.NEEDS_A_HUMAN
    assert "negation_change" not in inventory.FLAGGED


def _example(source: str, reference: str, direction: str) -> Example:
    return Example(
        example_id="probe",
        source=source,
        reference=reference,
        direction_name=direction,
        benchmark="fixture",
        split="dev",
    )


def _categories(source: str, reference: str, output: str, direction: str) -> set[str]:
    findings = inventory.inspect(_example(source, reference, direction), {"output": output})
    return {f.category for f in findings}


def test_an_empty_output_reports_only_that() -> None:
    """Every other check on an empty string would be noise."""
    found = _categories("ሰላም", "Nagaa", "", AMH_TO_GAZ.name)
    assert found == {"empty_translation"}


def test_a_copied_source_is_caught() -> None:
    assert "source_copy" in _categories("ሰላም", "Nagaa", "ሰላም", AMH_TO_GAZ.name)


def test_an_altered_digit_is_caught() -> None:
    found = _categories("በ2019 ተወለደ", "Bara 2019 dhalate", "Bara 2020 dhalate", AMH_TO_GAZ.name)
    assert "digit_sequence_changed" in found


def test_a_preserved_digit_is_not_flagged() -> None:
    found = _categories("በ2019 ተወለደ", "Bara 2019 dhalate", "Bara 2019 dhalate", AMH_TO_GAZ.name)
    assert "digit_sequence_changed" not in found


def test_the_digit_check_states_that_it_is_not_proof_of_an_error() -> None:
    """A spelled-out source numeral rendered as a digit trips it, correctly.

    The real smoke-test case: `ከሰማንያ` (eighty, spelled out) translated as
    `80` differs in digit characters and is a good translation. The finding has
    to carry that caveat or the tally reads as an error count.
    """
    findings = inventory.inspect(
        _example("ከሰማንያ በላይ", "saddeetamaa ol", AMH_TO_GAZ.name),
        {"output": "80 ol"},
    )
    digits = [f for f in findings if f.category == "digit_sequence_changed"]
    assert digits
    assert "not necessarily an error" in digits[0].detail


def test_no_detector_claims_a_named_entity_was_altered() -> None:
    """The withdrawn detector. Cross-script, verbatim presence is the wrong test.

    A correct translation transliterates `Dawit` to `ዳዊት`, so asking whether
    the source's capitalized token appears in the output is false for every good
    translation. Run on 40 real predictions the old check fired on 40 of 40.
    """
    findings = inventory.inspect(
        _example("Dawit kitaaba dubbisa", "ዳዊት መጽሐፍ ያነባል", GAZ_TO_AMH.name),
        {"output": "ዳዊት መጽሐፍ ያነባል"},
    )
    assert not [f for f in findings if f.category == "named_entity_alteration"]
    assert "named_entity_alteration" in inventory.NEEDS_A_HUMAN
    assert "named_entity_alteration" not in inventory.FLAGGED
    assert "named_entity_alteration" not in inventory.MECHANICAL


def test_a_correct_transliteration_produces_no_finding_at_all() -> None:
    """The case the withdrawn detector got wrong, pinned so it stays gone."""
    findings = inventory.inspect(
        _example("Dawit kitaaba dubbisa", "ዳዊት መጽሐፍ ያነባል", GAZ_TO_AMH.name),
        {"output": "ዳዊት መጽሐፍ ያነባል"},
    )
    assert not findings


def test_mechanical_and_flagged_findings_keep_their_classes() -> None:
    findings = inventory.inspect(
        _example("ሰላም ነህ?", "Nagaa jirtaa?", AMH_TO_GAZ.name), {"output": CYCLED}
    )
    classes = {f.category: f.evidence_class for f in findings}
    assert classes["phrase_cycling"] == "mechanical"
    assert all(value in {"mechanical", "flagged_candidate"} for value in classes.values())


def test_no_detector_ever_returns_a_human_confirmed_finding() -> None:
    """The third evidence class is empty by construction, not by circumstance."""
    probes = [
        ("ሰላም", "Nagaa", "", AMH_TO_GAZ.name),
        ("ሰላም ነህ?", "Nagaa jirtaa?", CYCLED, AMH_TO_GAZ.name),
        ("በ2019", "Bara 2019", "Bara 2020", AMH_TO_GAZ.name),
        ("Dawit dubbisa", "ዳዊት ያነባል", "ያነባል", GAZ_TO_AMH.name),
    ]
    for source, reference, output, direction in probes:
        findings = inventory.inspect(_example(source, reference, direction), {"output": output})
        assert all(f.evidence_class != "human_confirmed" for f in findings)


def test_categories_needing_a_human_have_no_detector() -> None:
    assert set(inventory.NEEDS_A_HUMAN) == {
        "morphological_error",
        "agreement_error",
        "dialect_difference",
        "named_entity_alteration",
        "negation_change",
    }
    assert not set(inventory.NEEDS_A_HUMAN) & (set(inventory.MECHANICAL) | set(inventory.FLAGGED))


def _benchmark(count: int) -> Benchmark:
    examples = tuple(
        Example(
            example_id=f"e{i}",
            source=f"source {i}",
            reference=f"reference {i}",
            direction_name=AMH_TO_GAZ.name,
            benchmark="fixture",
            split="dev",
        )
        for i in range(count)
    )
    return Benchmark(
        name="fixture",
        split="dev",
        direction=AMH_TO_GAZ,
        examples=examples,
        content_sha256="0" * 64,
        source_path="memory",
    )


def test_worksheet_rows_are_blinded_and_carry_controls() -> None:
    bench = _benchmark(10)
    predictions: dict[str, dict[str, object]] = {
        e.example_id: {"output": f"candidate {i}"} for i, e in enumerate(bench.examples)
    }
    rows = inventory.worksheet_rows(bench, predictions)

    assert len(rows) == 10
    assert sum(1 for row in rows if row["_control"]) == 2
    for row in rows:
        assert row["adequacy_1_to_5"] is None
        assert row["fluency_1_to_5"] is None
        assert "system" not in row
        assert "configuration" not in row
        assert "score" not in row
    controls = [row for row in rows if row["_control"]]
    assert all(row["candidate"].startswith("reference ") for row in controls)


def test_a_worksheet_skips_unanswered_examples() -> None:
    bench = _benchmark(6)
    partial: dict[str, dict[str, object]] = {"e0": {"output": "a"}, "e3": {"output": "b"}}
    rows = inventory.worksheet_rows(bench, partial)
    assert len(rows) == 2


def test_assignment_ids_are_opaque_and_unique() -> None:
    bench = _benchmark(8)
    predictions: dict[str, dict[str, object]] = {
        e.example_id: {"output": "x"} for e in bench.examples
    }
    ids = [row["assignment_id"] for row in inventory.worksheet_rows(bench, predictions)]
    assert len(set(ids)) == len(ids)
    assert all("e" not in str(i).split("-")[-1] for i in ids)


smoke = _load("smoke_translate")


def test_the_probe_set_covers_every_required_feature() -> None:
    features = {probe.feature for probe in smoke.PROBES}
    assert features == {
        "greeting",
        "everyday",
        "question",
        "negation",
        "numerals",
        "proper_name",
        "inflection",
        "long_vowel",
        "gemination",
        "hudhaa",
        "mixed_script",
        "long_sentence",
    }


def test_both_directions_are_probed() -> None:
    directions = {probe.direction for probe in smoke.PROBES}
    assert directions == {AMH_TO_GAZ, GAZ_TO_AMH}


def test_every_probe_carries_an_unvalidated_gloss() -> None:
    """A gloss says what a probe was meant to express, never what it does."""
    assert all(probe.gloss.strip() for probe in smoke.PROBES)


def test_the_hudhaa_probes_actually_contain_a_hudhaa() -> None:
    hudhaa = [p for p in smoke.PROBES if p.feature == "hudhaa"]
    assert hudhaa
    assert all("'" in p.text for p in hudhaa)


def test_the_gemination_and_vowel_probes_contain_doubled_letters() -> None:
    doubled = re.compile(r"(.)\1")
    for feature in ("gemination", "long_vowel"):
        probes = [p for p in smoke.PROBES if p.feature == feature]
        assert probes, feature
        assert all(doubled.search(p.text) for p in probes), feature


def test_the_mechanical_summary_refuses_to_claim_correctness() -> None:
    probe = smoke.PROBES[0]
    translation = _fake_translation("Nagaa jirtaa")
    described = smoke.mechanics(probe, translation).describe()
    assert described["mechanically_clean"] is True
    assert "is evidence that the translation is correct" in str(described["what_this_does_not_say"])


def test_a_cycled_output_is_not_mechanically_clean() -> None:
    probe = next(p for p in smoke.PROBES if p.direction is AMH_TO_GAZ)
    assert not smoke.mechanics(probe, _fake_translation(CYCLED)).mechanically_clean


class _FakeTranslation:
    def __init__(self, text: str) -> None:
        self.text = text
        self.truncated = False


def _fake_translation(text: str) -> _FakeTranslation:
    return _FakeTranslation(text)
