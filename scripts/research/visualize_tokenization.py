"""Show what a tokenizer does to a sentence, in the terminal and as HTML.

Phase K. For any Amharic or Afaan Oromoo input it displays the original text,
the normalized text, the pieces, the ids, the counts, the unknown tokens, the
language and special tokens, the detokenized output and the round-trip
difference, for several tokenizers side by side.

**No corpus sentence reaches a tracked artifact.** The built-in examples in
``visualize.EXAMPLES`` are written for this purpose and are not translations of
each other; the HTML report is written under ``artifacts/``, which is
untracked; and ``--text`` shows only what the caller typed.

Usage::

    uv run python scripts/research/visualize_tokenization.py
    uv run python scripts/research/visualize_tokenization.py --text "ja'a mana" --language gaz_Latn
    uv run python scripts/research/visualize_tokenization.py --html
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.tokenization import pretrained, visualize, workbench
from fidelqubee.tokenization.evaluation import Candidate
from fidelqubee.tokenization.visualize import TokenView

DEFAULT_HTML = Path("artifacts/round04/tokenization-report.html")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", default=[], help="text to tokenize")
    parser.add_argument(
        "--language",
        default="",
        help=f"{pretrained.AMHARIC}, {pretrained.GAZ} or mixed; required with --text",
    )
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument("--tokenizers", type=Path, default=workbench.TOKENIZER_ROOT)
    parser.add_argument(
        "--html",
        nargs="?",
        type=Path,
        const=DEFAULT_HTML,
        default=None,
        help=f"also write an HTML report (default path {DEFAULT_HTML})",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.text and not args.language:
        parser.error(
            "--language is required with --text: neither pretrained tokenizer "
            "here will guess, because the guess is English."
        )

    inputs: list[tuple[str, str, str]] = (
        [(args.language, text, "supplied on the command line") for text in args.text]
        if args.text
        else list(visualize.EXAMPLES)
    )

    bench = workbench.load(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"), corpus=args.corpus
    )
    by_language = workbench.candidates(bench, root=args.tokenizers)

    grouped: list[tuple[str, str, Sequence[TokenView]]] = []
    for language, text, note in inputs:
        pool: Sequence[Candidate] = by_language.get(language, next(iter(by_language.values())))
        views = [visualize.view(candidate, language, text) for candidate in pool]
        grouped.append((f"{language}: {note}", text, views))
        print(visualize.render_terminal(views))

    if args.html is not None:
        report = visualize.render_html(
            grouped,
            footnote=(
                "Every example is synthetic text written for this report. No "
                "corpus sentence appears here."
            ),
        )
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(report, encoding="utf-8")
        print(f"\nwritten: {args.html.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
