#!/usr/bin/env python3
"""Research CLI: inspect artifacts, translate, benchmark, score.

Every command runs real inference against the pinned checkpoint. There are no
canned demonstration outputs anywhere in this file, and no command prints a
number it did not compute.

    fq.py inspect                               artifact inventory and digests
    fq.py amharic "<sentence>"                  amh_Ethi -> gaz_Latn
    fq.py oromo "<sentence>"                    gaz_Latn -> amh_Ethi
    fq.py benchmark --split dev --limit 50      run a subset
    fq.py benchmark --split devtest             run a full split
    fq.py benchmark --split dev --resume        continue an interrupted run
    fq.py benchmark --adapter <dir> ...         the same, through a LoRA adapter
    fq.py score --split dev                     metrics over existing predictions
    fq.py metadata                              session configuration, no weights
    fq.py chat                                  load once, translate line by line

`--adapter` attaches a PEFT adapter whose `fidelqubee-adapter.json` card is
verified against the loaded checkpoint's revision and weight digest first. The
adapter's identity is part of the predictions path and of the configuration
hash, so an adapted run can never resume from the baseline's predictions.

Exit codes: 0 success, 1 a blocked precondition (checkpoint absent, run
incomplete), 2 a usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from fidelqubee.evaluation import baselines, metrics
from fidelqubee.evaluation.runner import (
    BenchmarkError,
    align,
    existing_predictions,
    load_benchmark,
    run,
    subset,
)
from fidelqubee.inference import sentences
from fidelqubee.inference.artifacts import ArtifactError, resolve
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    GAZ_TO_AMH,
    LENGTH_RATIO,
    NO_REPEAT_NGRAM,
    PREPARATIONS,
    PUNCTUATED,
    Direction,
    GenerationSettings,
    Preparation,
    TranslationSession,
)

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
PREDICTIONS = Path("artifacts/round05/predictions")
BLOCKED = 1
USAGE = 2


def _preparation(name: str) -> Preparation:
    for candidate in PREPARATIONS:
        if candidate.name == name:
            return candidate
    raise SystemExit(f"unknown preparation {name!r}; have {[p.name for p in PREPARATIONS]}")


def _interactive(args: argparse.Namespace) -> bool:
    """Whether this command translates for a person rather than for a score.

    Those commands store weights in 8 bits unless given ``--full-precision``,
    stop output that runs past twice the input's length, never repeat four
    tokens in a row, and prepare text with :data:`PUNCTUATED` unless given
    ``--preparation``. ``benchmark`` and ``score`` do none of these, so every
    reported number stays the published checkpoint's under its registered
    decoding.
    """
    return hasattr(args, "full_precision")


def _settings(args: argparse.Namespace) -> GenerationSettings:
    return GenerationSettings(
        num_beams=args.beams,
        max_new_tokens=args.max_new_tokens,
        length_penalty=args.length_penalty,
        length_ratio=LENGTH_RATIO if _interactive(args) else None,
        no_repeat_ngram_size=NO_REPEAT_NGRAM if _interactive(args) else 0,
    )


def _session(args: argparse.Namespace) -> TranslationSession:
    print(
        "loading model (first run after a model change re-verifies 2.46 GB)...",
        file=sys.stderr,
        flush=True,
    )
    session = TranslationSession.load(
        preparation=_preparation(args.preparation),
        settings=_settings(args),
        threads=args.threads,
        adapter=getattr(args, "adapter", None),
        quantize=_interactive(args) and not args.full_precision,
    )
    if session.quantization_note:
        print(f"full precision: {session.quantization_note}", file=sys.stderr)
    return session


def _predictions_path(args: argparse.Namespace, direction: Direction) -> Path:
    """A path that names every setting the predictions depend on.

    Two configurations never share a file, so a resume cannot accidentally
    continue a different system's run, and a stale file cannot be scored as a
    new one.
    """
    stem = f"{args.split}.{direction.source}-{direction.target}.{args.preparation}"
    adapter: Path | None = getattr(args, "adapter", None)
    if adapter is not None:
        # The run id, which is the adapter directory's parent. Two adapters
        # scored on the same benchmark with the same settings must not share a
        # predictions file, and neither may share one with the baseline.
        stem = f"{stem}.{adapter.parent.name or adapter.name}"
    offset: int = getattr(args, "offset", 0)
    if offset:
        stem = f"{stem}.from{offset}"
    out: Path = args.out
    return out / f"{stem}.beam{args.beams}.jsonl"


def inspect(_: argparse.Namespace) -> int:
    """Print the artifact inventory without loading a single weight.

    Re-reads every byte: this is the explicit integrity check, so it never
    trusts digests remembered from an earlier run.
    """
    try:
        inventory = resolve(require_weights=False, verification_cache=None)
    except ArtifactError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED
    print(json.dumps(inventory.describe(), indent=2, ensure_ascii=False))
    if not inventory.weights_present:
        print("\nblocked: weights absent, so no translation is possible", file=sys.stderr)
        return BLOCKED
    return 0


def metadata(args: argparse.Namespace) -> int:
    """Print the full session configuration, which requires loading the model."""
    session = _session(args)
    print(json.dumps(session.describe(), indent=2, ensure_ascii=False))
    return 0


def translate(args: argparse.Namespace, target: Direction) -> int:
    session = _session(args)
    results = session.translate(list(args.sentences), target)
    for translation in results:
        if args.json:
            print(json.dumps(translation.describe(), indent=2, ensure_ascii=False))
        else:
            print(f"{target.source}: {translation.source}")
            print(f"{target.target}: {translation.text}")
            print(
                f"  [{translation.input_tokens} in, {translation.generated_tokens} out, "
                f"forced_bos={translation.forced_bos_token_id}, "
                f"{translation.seconds:.2f}s, {session.settings.strategy}, {session.weights}]"
            )
            if translation.truncated:
                print("  WARNING: input was truncated; this translates part of the sentence")
    return 0


CHAT_HELP = "/am  Amharic -> Afaan Oromoo   /om  Afaan Oromoo -> Amharic   /quit  exit"


def chat_loop(
    translate_one: Callable[[str, Direction], str],
    read: Callable[[str], str | None],
    write: Callable[[str], None],
    direction: Direction = AMH_TO_GAZ,
) -> None:
    """Translate each line in the current direction; /am and /om switch it.

    The direction is always the user's explicit choice and never detected from
    the text, the same contract as the `amharic` and `oromo` commands.
    ``read`` takes the prompt and returns a line, or ``None`` at end of input.
    """
    write(CHAT_HELP)
    while (raw := read(f"{direction.source}> ")) is not None:
        line = raw.strip()
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            return
        if line in ("/am", "/om"):
            direction = AMH_TO_GAZ if line == "/am" else GAZ_TO_AMH
        elif line.startswith("/"):
            write(CHAT_HELP)
        else:
            write(f"{direction.target}: {translate_one(line, direction)}")


def _read_line(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def chat(args: argparse.Namespace) -> int:
    session = _session(args)
    session.warm()

    def translate_one(text: str, direction: Direction) -> str:
        # One sentence per input, as the model was trained; see translate_web.py.
        results = session.translate(sentences.split(text, direction.source), direction)
        seconds = sum(result.seconds for result in results)
        return f"{' '.join(result.text for result in results)}   [{seconds:.1f}s]"

    chat_loop(translate_one, _read_line, print)
    return 0


def benchmark(args: argparse.Namespace) -> int:
    direction = AMH_TO_GAZ if args.direction == AMH_TO_GAZ.name else GAZ_TO_AMH
    try:
        bench = load_benchmark(
            args.benchmark,
            direction=direction,
            split=args.split,
            limit=args.limit,
            offset=args.offset,
        )
    except BenchmarkError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED

    session = _session(args)
    output = _predictions_path(args, direction)
    try:
        report = run(
            session,
            bench,
            output,
            batch_size=args.batch_size,
            resume=args.resume,
            progress=lambda message: print(message, flush=True),
            max_batches=args.max_batches,
        )
    except BenchmarkError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED

    print(json.dumps(report.describe(), indent=2, ensure_ascii=False))
    print(f"\npredictions: {output}")
    if not report.complete:
        print(
            f"PARTIAL: {report.predicted} of {report.expected}. Re-run with --resume "
            "to continue; scoring this now scores a subset.",
            file=sys.stderr,
        )
        return BLOCKED
    return 0


def score(args: argparse.Namespace) -> int:
    direction = AMH_TO_GAZ if args.direction == AMH_TO_GAZ.name else GAZ_TO_AMH
    try:
        bench = load_benchmark(
            args.benchmark,
            direction=direction,
            split=args.split,
            limit=args.limit,
            offset=args.offset,
        )
    except BenchmarkError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED

    output = _predictions_path(args, direction)
    predictions = existing_predictions(output)
    if not predictions:
        print(f"blocked: no predictions at {output}", file=sys.stderr)
        return BLOCKED

    scored = bench
    partial = len(predictions) < len(bench.examples)
    if partial:
        scored = subset(bench, predictions)
        print(
            f"PARTIAL: scoring {len(scored.examples)} of {len(bench.examples)} examples. "
            "This is a subset score and is not the split's score.",
            file=sys.stderr,
        )

    hypotheses, references = align(scored, predictions)
    result = metrics.score(
        hypotheses,
        references,
        direction=direction.name,
        benchmark=scored.name,
        split=scored.split,
    )
    payload: dict[str, object] = {
        **result.describe(),
        "benchmark_content_sha256": scored.content_sha256,
        "expected_examples_in_split": len(bench.examples),
        "complete": not partial,
        "status": "complete" if not partial else "PARTIAL",
        "predictions": str(output),
        "adapter": str(args.adapter) if args.adapter else None,
        "fine_tuned": args.adapter is not None,
    }
    if args.bootstrap:
        payload["confidence_intervals"] = [
            metrics.bootstrap(
                hypotheses, references, metric_name=name, resamples=args.resamples
            ).describe()
            for name in ("BLEU", "chrF++")
        ]
    if args.controls:
        payload["diagnostic_controls"] = [
            {
                **base.describe(),
                **metrics.score(
                    list(base.hypotheses),
                    references,
                    direction=direction.name,
                    benchmark=scored.name,
                    split=scored.split,
                    include_spbleu=False,
                ).describe(),
            }
            for base in baselines.build_all(scored)
        ]
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _import_stage(stage: str) -> None:
    """Make one pipeline stage's scripts importable, wherever this file sits.

    The stage scripts are files in ``src/<stage>/``, not a package, so the
    folder goes on ``sys.path``. The repository root is found by walking up to
    the folder that holds ``src/<stage>/``.
    """
    for parent in Path(__file__).resolve().parents:
        folder = parent / "src" / stage
        if folder.is_dir():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            return
    raise FileNotFoundError(f"src/{stage} was not found above {__file__}")


def train(args: argparse.Namespace) -> int:
    """Delegate to src/04_train/train_adapter.py with its own arguments."""
    _import_stage("04_train")
    from train_adapter import main as run  # noqa: PLC0415

    return run(args.forward)


def compare(args: argparse.Namespace) -> int:
    """Delegate to src/05_eval/compare_models.py with its own arguments."""
    _import_stage("05_eval")
    from compare_models import main as run  # noqa: PLC0415

    return run(args.forward)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preparation", default="conservative")
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="a PEFT adapter directory holding fidelqubee-adapter.json",
    )


def _fast(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(preparation=PUNCTUATED.name)
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="keep the weights in 32 bits: slower, and the numbers every reported score measured",
    )


def _benchmark_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--split", default="dev", choices=("dev", "devtest"))
    parser.add_argument(
        "--direction", default=AMH_TO_GAZ.name, choices=(AMH_TO_GAZ.name, GAZ_TO_AMH.name)
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="skip the first N examples after sorting; --offset 40 is the complement of "
        "--limit 40, the part of devtest whose outputs have never been inspected",
    )
    parser.add_argument("--out", type=Path, default=PREDICTIONS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fq.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="artifact inventory and digest verification")

    meta = sub.add_parser("metadata", help="session configuration, after loading the model")
    _common(meta)
    _fast(meta)

    for name, help_text in (
        ("amharic", "translate Amharic into Afaan Oromoo"),
        ("oromo", "translate Afaan Oromoo into Amharic"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("sentences", nargs="+")
        command.add_argument("--json", action="store_true")
        _common(command)
        _fast(command)

    chatting = sub.add_parser("chat", help="load the model once, then translate line by line")
    _common(chatting)
    _fast(chatting)

    bench = sub.add_parser("benchmark", help="translate a benchmark split")
    _benchmark_args(bench)
    _common(bench)
    bench.add_argument("--batch-size", type=int, default=8)
    bench.add_argument("--resume", action="store_true")
    bench.add_argument("--max-batches", type=int, default=None)

    scoring = sub.add_parser("score", help="metrics over an existing prediction file")
    _benchmark_args(scoring)
    _common(scoring)
    scoring.add_argument("--bootstrap", action="store_true")
    scoring.add_argument("--resamples", type=int, default=metrics.DEFAULT_RESAMPLES)
    scoring.add_argument("--controls", action="store_true")

    # Delegating rather than restating: train_adapter.py and compare_models.py
    # own their arguments, and a second copy here would drift from them. This
    # exists so that the round has one entry point, not a second CLI. The `--`
    # is argparse's: REMAINDER does not win against the top-level -h.
    for name, help_text in (
        ("train", "fine-tune an adapter; `fq.py train -- --help` for its flags"),
        ("compare", "paired comparison; `fq.py compare -- --help` for its flags"),
    ):
        delegated = sub.add_parser(name, help=help_text, add_help=False)
        delegated.add_argument("forward", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    commands: dict[str, Callable[[argparse.Namespace], int]] = {
        "inspect": inspect,
        "metadata": metadata,
        "amharic": lambda a: translate(a, AMH_TO_GAZ),
        "oromo": lambda a: translate(a, GAZ_TO_AMH),
        "chat": chat,
        "benchmark": benchmark,
        "score": score,
        "train": train,
        "compare": compare,
    }
    try:
        return commands[args.command](args)
    except ArtifactError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED
    except (ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return USAGE


if __name__ == "__main__":
    raise SystemExit(main())
