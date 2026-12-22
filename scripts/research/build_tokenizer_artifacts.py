"""Build every permitted Round 04 tokenizer artifact, in dependency order.

One command for the whole round. Each step runs as a subprocess so that one
failure does not abort the rest and every exit code is reported, which is what
makes the output usable as evidence rather than as reassurance.

**Authorized data only.** Every step that fits an artifact calls
``assert_authorized`` before writing anything, so this script cannot widen the
training corpus even if invoked with a different corpus path.

Usage::

    uv run python scripts/research/build_tokenizer_artifacts.py
    uv run python scripts/research/build_tokenizer_artifacts.py --skip model-compatibility
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

STEPS: tuple[tuple[str, str], ...] = (
    ("training-manifest", "pipeline/04_train/build_training_manifest.py"),
    ("round03-verification", "scripts/research/verify_round03.py"),
    ("pretrained-audit", "scripts/research/audit_pretrained_tokenizers.py"),
    ("algorithms", "scripts/research/demonstrate_algorithms.py"),
    ("train-tokenizers", "pipeline/03_tokenizer/train_tokenizers.py"),
    ("comparison", "scripts/research/evaluate_tokenizers.py"),
    ("normalization", "scripts/research/normalization_tokenization_study.py"),
    ("model-compatibility", "scripts/research/verify_model_compatibility.py"),
    ("performance", "scripts/research/measure_tokenizer_performance.py"),
    ("visualization", "scripts/research/visualize_tokenization.py"),
)
"""Ordered because later steps read earlier artifacts.

``train-tokenizers`` must precede ``comparison``, which reads the fitted models,
and ``training-manifest`` precedes everything that needs the authorized
partition. ``training-manifest`` exits 1 by design when authorized data is
insufficient for custom vocabulary engineering, which it is, so its exit code is
expected rather than fatal.
"""

EXPECTED_NONZERO = {"training-manifest": 1}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip", action="append", default=[], help="step name to skip")
    parser.add_argument(
        "--html",
        action="store_true",
        help="pass --html to the visualization step",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    results: list[tuple[str, int, float, bool]] = []
    for name, script in STEPS:
        if name in args.skip:
            print(f"--- {name}: skipped")
            continue
        command = [sys.executable, script]
        if name == "visualization" and args.html:
            command.append("--html")
        print(f"--- {name}: {' '.join(command)}", flush=True)
        started = time.monotonic()
        code = subprocess.run(command, check=False).returncode
        elapsed = time.monotonic() - started
        as_expected = code == EXPECTED_NONZERO.get(name, 0)
        results.append((name, code, elapsed, as_expected))
        print(
            f"--- {name}: exit {code} in {elapsed:.1f}s{'' if as_expected else '  UNEXPECTED'}",
            flush=True,
        )

    print(f"\n{'step':24}{'exit':>6}{'seconds':>10}  verdict")
    for name, code, elapsed, as_expected in results:
        expected = EXPECTED_NONZERO.get(name, 0)
        verdict = "as expected" if as_expected else f"expected {expected}"
        print(f"{name:24}{code:>6}{elapsed:>10.1f}  {verdict}")

    unexpected = [name for name, _, _, ok in results if not ok]
    if unexpected:
        print(f"\nunexpected exit codes: {unexpected}")
        return 1
    artifacts = sorted(Path("artifacts/round04").glob("*.json"))
    print(f"\n{len(artifacts)} json artifacts under artifacts/round04")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
