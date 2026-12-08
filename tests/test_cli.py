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

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fq.py"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("fq_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fq_cli"] = module
    spec.loader.exec_module(module)
    return module


fq = _load()


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        fq.build_parser().parse_args([])  # type: ignore[attr-defined]
    assert exit_info.value.code == 2


def test_only_the_two_official_splits_are_accepted() -> None:
    parser = fq.build_parser()  # type: ignore[attr-defined]
    assert parser.parse_args(["benchmark", "--split", "dev"]).split == "dev"
    assert parser.parse_args(["benchmark", "--split", "devtest"]).split == "devtest"
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--split", "train"])


def test_only_the_two_directions_are_accepted() -> None:
    parser = fq.build_parser()  # type: ignore[attr-defined]
    assert parser.parse_args(["benchmark", "--direction", "gaz_Latn->amh_Ethi"]).direction == (
        "gaz_Latn->amh_Ethi"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--direction", "amh_Ethi->eng_Latn"])


def test_deterministic_decoding_is_the_default() -> None:
    args = fq.build_parser().parse_args(["amharic", "ሰላም"])  # type: ignore[attr-defined]
    settings = fq._settings(args)  # type: ignore[attr-defined]
    assert settings.to_kwargs()["do_sample"] is False
    assert settings.num_beams == 4
    assert args.preparation == "conservative"


def test_the_prediction_path_names_every_setting_it_depends_on(tmp_path: Path) -> None:
    """Two configurations must never write to one file."""
    parser = fq.build_parser()  # type: ignore[attr-defined]
    base = ["benchmark", "--out", str(tmp_path)]
    beam4 = parser.parse_args([*base, "--beams", "4"])
    beam1 = parser.parse_args([*base, "--beams", "1"])
    raw = parser.parse_args([*base, "--preparation", "raw"])
    devtest = parser.parse_args([*base, "--split", "devtest"])

    forward = fq.AMH_TO_GAZ  # type: ignore[attr-defined]
    paths = {
        fq._predictions_path(args, forward)  # type: ignore[attr-defined]
        for args in (beam4, beam1, raw, devtest)
    }
    assert len(paths) == 4
    assert all(path.parent == tmp_path for path in paths)

    backward = fq.GAZ_TO_AMH  # type: ignore[attr-defined]
    assert fq._predictions_path(beam4, forward) != fq._predictions_path(  # type: ignore[attr-defined]
        beam4, backward
    )


def test_an_unknown_preparation_is_refused() -> None:
    with pytest.raises(SystemExit, match="unknown preparation"):
        fq._preparation("aggressive-lowercase")  # type: ignore[attr-defined]


def test_every_named_preparation_resolves() -> None:
    for name in ("raw", "conservative", "folded"):
        assert fq._preparation(name).name == name  # type: ignore[attr-defined]


def test_score_is_blocked_when_no_predictions_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    benchmark = Path("data/benchmarks/flores200.jsonl")
    if not benchmark.exists():
        pytest.skip("benchmark data is never committed")
    code = fq.main(  # type: ignore[attr-defined]
        ["score", "--split", "dev", "--out", str(tmp_path), "--limit", "5"]
    )
    assert code == fq.BLOCKED  # type: ignore[attr-defined]
    assert "no predictions at" in capsys.readouterr().err


def test_a_missing_benchmark_file_is_blocked_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = fq.main(  # type: ignore[attr-defined]
        ["score", "--benchmark", str(tmp_path / "absent.jsonl"), "--out", str(tmp_path)]
    )
    assert code == fq.BLOCKED  # type: ignore[attr-defined]
    assert "does not exist" in capsys.readouterr().err


def test_blocked_and_usage_codes_are_distinct() -> None:
    assert fq.BLOCKED == 1  # type: ignore[attr-defined]
    assert fq.USAGE == 2  # type: ignore[attr-defined]
