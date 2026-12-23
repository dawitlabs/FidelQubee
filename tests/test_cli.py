"""The research CLI's argument handling, exit codes and blocked paths.

No test here loads the checkpoint. What is checked is that the CLI refuses
clearly when a precondition is missing, that a prediction path encodes every
setting its contents depend on, and that the exit codes distinguish a blocked
precondition from a usage error -- because a caller that cannot tell those apart
will retry the wrong one.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from fidelqubee.inference.session import LENGTH_RATIO, NO_REPEAT_NGRAM, Direction

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "07_app" / "fq.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fq_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fq_cli"] = module
    spec.loader.exec_module(module)
    return module


fq = _load()


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        fq.build_parser().parse_args([])
    assert exit_info.value.code == 2


def test_only_the_two_official_splits_are_accepted() -> None:
    parser = fq.build_parser()
    assert parser.parse_args(["benchmark", "--split", "dev"]).split == "dev"
    assert parser.parse_args(["benchmark", "--split", "devtest"]).split == "devtest"
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--split", "train"])


def test_only_the_two_directions_are_accepted() -> None:
    parser = fq.build_parser()
    assert parser.parse_args(["benchmark", "--direction", "gaz_Latn->amh_Ethi"]).direction == (
        "gaz_Latn->amh_Ethi"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--direction", "amh_Ethi->eng_Latn"])


def test_deterministic_decoding_is_the_default() -> None:
    args = fq.build_parser().parse_args(["amharic", "ሰላም"])
    settings = fq._settings(args)
    assert settings.to_kwargs()["do_sample"] is False
    assert settings.num_beams == 4
    assert args.preparation == "punctuated", "the translator reads ፡፡ as ።"
    assert fq.build_parser().parse_args(["benchmark"]).preparation == "conservative"


def test_only_the_translating_commands_are_made_fast() -> None:
    """benchmark and score keep the decoding every reported score was measured with."""
    parser = fq.build_parser()
    for command in (["amharic", "ሰላም"], ["oromo", "Akkam"], ["chat"], ["metadata"]):
        args = parser.parse_args(command)
        assert fq._interactive(args)
        assert args.full_precision is False
        settings = fq._settings(args)
        assert settings.length_ratio == LENGTH_RATIO
        assert settings.no_repeat_ngram_size == NO_REPEAT_NGRAM
    for command in (["benchmark"], ["score"]):
        args = parser.parse_args(command)
        assert not fq._interactive(args)
        settings = fq._settings(args)
        assert settings.length_ratio is None
        assert settings.no_repeat_ngram_size == 0
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--full-precision"])


def test_the_prediction_path_names_every_setting_it_depends_on(tmp_path: Path) -> None:
    """Two configurations must never write to one file."""
    parser = fq.build_parser()
    base = ["benchmark", "--out", str(tmp_path)]
    beam4 = parser.parse_args([*base, "--beams", "4"])
    beam1 = parser.parse_args([*base, "--beams", "1"])
    raw = parser.parse_args([*base, "--preparation", "raw"])
    devtest = parser.parse_args([*base, "--split", "devtest"])

    forward = fq.AMH_TO_GAZ
    paths = {fq._predictions_path(args, forward) for args in (beam4, beam1, raw, devtest)}
    assert len(paths) == 4
    assert all(path.parent == tmp_path for path in paths)

    backward = fq.GAZ_TO_AMH
    assert fq._predictions_path(beam4, forward) != fq._predictions_path(beam4, backward)


def test_an_unknown_preparation_is_refused() -> None:
    with pytest.raises(SystemExit, match="unknown preparation"):
        fq._preparation("aggressive-lowercase")


def test_every_named_preparation_resolves() -> None:
    for name in ("raw", "conservative", "folded"):
        assert fq._preparation(name).name == name


def test_score_is_blocked_when_no_predictions_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    benchmark = Path("data/benchmarks/flores200.jsonl")
    if not benchmark.exists():
        pytest.skip("benchmark data is never committed")
    code = fq.main(["score", "--split", "dev", "--out", str(tmp_path), "--limit", "5"])
    assert code == fq.BLOCKED
    assert "no predictions at" in capsys.readouterr().err


def test_a_missing_benchmark_file_is_blocked_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = fq.main(["score", "--benchmark", str(tmp_path / "absent.jsonl"), "--out", str(tmp_path)])
    assert code == fq.BLOCKED
    assert "does not exist" in capsys.readouterr().err


def test_blocked_and_usage_codes_are_distinct() -> None:
    assert fq.BLOCKED == 1
    assert fq.USAGE == 2


def _chat(lines: list[str]) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    feed = iter(lines)
    prompts: list[str] = []
    translated: list[tuple[str, str]] = []
    written: list[str] = []

    def read(prompt: str) -> str | None:
        prompts.append(prompt)
        return next(feed, None)

    def translate_one(text: str, direction: Direction) -> str:
        translated.append((text, direction.name))
        return "out"

    fq.chat_loop(translate_one, read, written.append)
    return translated, prompts, written


def test_chat_starts_amharic_to_oromo_and_switches_only_on_command() -> None:
    translated, prompts, _ = _chat(["ሰላም", "/om", "Akkam jirtu?", "/am", "ሰላም"])
    assert translated == [
        ("ሰላም", "amh_Ethi->gaz_Latn"),
        ("Akkam jirtu?", "gaz_Latn->amh_Ethi"),
        ("ሰላም", "amh_Ethi->gaz_Latn"),
    ]
    assert prompts[:3] == ["amh_Ethi> ", "amh_Ethi> ", "gaz_Latn> "]


def test_chat_never_detects_the_direction_from_the_script() -> None:
    translated, _, _ = _chat(["Akkam jirtu?"])
    assert translated == [("Akkam jirtu?", "amh_Ethi->gaz_Latn")]


def test_chat_ends_on_quit_or_end_of_input_and_skips_blank_lines() -> None:
    translated, _, _ = _chat(["", "   ", "/quit", "never translated"])
    assert translated == []
    translated, _, _ = _chat([])
    assert translated == []


def test_an_unknown_chat_command_prints_help_instead_of_translating() -> None:
    translated, _, written = _chat(["/help"])
    assert translated == []
    assert written.count(fq.CHAT_HELP) == 2


def test_chat_is_a_cli_command() -> None:
    assert fq.build_parser().parse_args(["chat", "--beams", "2"]).command == "chat"
