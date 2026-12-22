"""Translate in the browser, on this machine only.

    make web                                    http://127.0.0.1:7860, through this
                                                project's LoRA adapter if it is here
    translate_web.py                            the published checkpoint

The page is served to 127.0.0.1 and nowhere else. Nothing typed into it is
stored, and Gradio's telemetry, run history and share links are switched off.
"""

from __future__ import annotations

import argparse
import html
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fidelqubee.inference.artifacts import ArtifactError
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    GAZ_TO_AMH,
    MAX_INPUT_TOKENS,
    Direction,
    GenerationSettings,
    Translation,
    TranslationSession,
    direction,
)
from fidelqubee.training.adapter import AdapterError

if TYPE_CHECKING:
    import gradio as gr

HOST = "127.0.0.1"
LANGUAGES = {AMH_TO_GAZ.source: "Amharic", GAZ_TO_AMH.source: "Afaan Oromoo"}
EXAMPLES = (("ሰላም ለሁላችሁ", AMH_TO_GAZ.name), ("Akkam jirtu?", GAZ_TO_AMH.name))
WORD_START = "\u2581"
READY = "The first translation takes the longest."

FONT = "'Noto Sans', 'Noto Serif Ethiopic', system-ui, sans-serif"
CSS = f"""
.gradio-container {{
  --page: oklch(97.5% 0.004 200); --surface: oklch(100% 0 0); --ink: oklch(24% 0.02 220);
  --quiet: oklch(46% 0.02 220); --line: oklch(86% 0.01 210);
  --accent: oklch(43% 0.08 195); --accent-strong: oklch(36% 0.075 195); --on-accent: oklch(99% 0 0);
  --error: oklch(47% 0.17 27);
  --body-background-fill: var(--page); --body-text-color: var(--ink);
  --block-label-text-color: var(--ink); --block-title-text-color: var(--ink);
  --input-background-fill: var(--surface); --input-border-color: var(--line);
  --input-placeholder-color: var(--quiet); --border-color-primary: var(--line);
  --font: {FONT};
  --color-accent: var(--accent); --loader-color: var(--accent);
  --checkbox-background-color-selected: var(--accent);
  --checkbox-border-color-selected: var(--on-accent);
  --checkbox-border-color-focus: var(--on-accent);
  background: var(--page); color: var(--ink); font-family: {FONT};
}}
.dark .gradio-container {{
  --page: oklch(20% 0.012 220); --surface: oklch(25% 0.014 220); --ink: oklch(94% 0.006 200);
  --quiet: oklch(76% 0.015 210); --line: oklch(38% 0.016 215);
  --accent: oklch(80% 0.09 190); --accent-strong: oklch(87% 0.08 190);
  --on-accent: oklch(20% 0.03 200); --error: oklch(82% 0.1 27);
}}
.gradio-container main.app {{ max-width: 1088px !important; padding: 40px 24px !important; }}
.gradio-container .block, .gradio-container .form {{
  background: none; border: 0; box-shadow: none; padding: 0; overflow: visible;
}}
.gradio-container .html-container {{ padding: 0; }}
#title h1 {{ font-size: 30px; line-height: 1.25; font-weight: 600; margin: 0 0 8px;
  color: var(--ink); }}
#title p {{ font-size: 15px; line-height: 1.55; margin: 0; max-width: 78ch;
  color: var(--quiet); }}
#direction {{ margin-top: 8px; }}
#direction label {{ min-height: 44px; padding-inline: 18px; border-radius: 8px; font-size: 16px;
  background: var(--surface); color: var(--ink); border: 1px solid var(--line); }}
#direction label.selected {{ background: var(--accent); color: var(--on-accent);
  border-color: var(--accent); }}
#panes .form {{ display: grid; gap: 24px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); }}
#panes [data-testid="block-info"] {{ font-size: 16px; font-weight: 600; }}
#panes textarea {{ font-size: 21px; line-height: 1.65; padding: 16px; border-radius: 8px;
  border: 1px solid var(--line); background: var(--surface); box-shadow: none; }}
#panes [data-testid="block-info"] .validation-error {{ color: var(--error); }}
#panes textarea.validation-error {{
  border: 2px solid var(--error) !important; box-shadow: none !important;
}}
#panes .wrap.full:not(.hide) {{ top: 30px; height: auto; background: var(--surface);
  border: 1px solid var(--line); border-radius: 8px; }}
#panes textarea:focus-visible, #direction label:has(input:focus-visible),
.gradio-container button:focus-visible {{
  outline: 3px solid var(--accent) !important; outline-offset: 2px;
}}
#translate {{ align-self: flex-start; flex: none; width: auto; min-width: 220px;
  min-height: 48px; font-size: 17px; border-radius: 8px;
  background: var(--accent); color: var(--on-accent); }}
#status p {{ font-size: 16px; line-height: 1.5; margin: 0; color: var(--ink); }}
#compare label {{ font-size: 16px; min-height: 32px; align-items: center; color: var(--ink); }}
#steps h2 {{ font-size: 18px; font-weight: 600; margin: 8px 0 0; color: var(--ink); }}
#steps dl {{ margin: 0; padding: 14px 0; border-bottom: 1px solid var(--line); }}
#steps dl > div {{ display: grid; grid-template-columns: 150px minmax(0, 1fr); gap: 16px;
  padding: 5px 0; }}
#steps dt {{ font-size: 15px; font-weight: 400; color: var(--quiet); }}
#steps dd {{ font-size: 17px; line-height: 1.5; margin: 0; color: var(--ink);
  overflow-wrap: anywhere; }}
#steps ul {{ display: flex; flex-wrap: wrap; gap: 6px; list-style: none; margin: 0; padding: 0; }}
#steps li {{ margin: 0; padding: 1px 8px; border: 1px solid var(--line); border-radius: 5px;
  background: var(--surface); }}
#examples .label svg {{ display: none; }}
#examples .label {{ font-size: 15px; color: var(--quiet); }}
#examples button {{ min-height: 44px; padding-inline: 16px; font-size: 17px; border-radius: 8px;
  border: 1px solid var(--line); background: var(--surface); color: var(--ink); }}
@media (hover: hover) {{ #translate:hover {{ background: var(--accent-strong); }} }}
@media (max-width: 480px) {{
  .gradio-container main.app {{ padding: 24px 16px !important; }}
  #translate, #direction label {{ width: 100%; }}
  #steps dl > div {{ grid-template-columns: 1fr; gap: 2px; }}
}}
"""


class Translator(Protocol):
    """What the page needs from a :class:`TranslationSession`."""

    settings: GenerationSettings

    def count_tokens(self, text: str, language: str) -> int: ...

    def translate(self, texts: Sequence[str], target: Direction) -> tuple[Translation, ...]: ...

    def translate_with_base(
        self, texts: Sequence[str], target: Direction
    ) -> tuple[Translation, ...]: ...

    def subwords(self, translation: Translation) -> tuple[str, ...]: ...


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def refusal(session: Translator, text: str, target: Direction) -> str:
    """Why ``text`` cannot be translated honestly, or an empty string if it can."""
    lines = _lines(text)
    if not lines:
        return f"Type some {LANGUAGES[target.source]} text first."
    tokens = sum(session.count_tokens(line, target.source) for line in lines)
    if tokens >= MAX_INPUT_TOKENS:
        return (
            f"This text is {tokens} tokens long and the limit is {MAX_INPUT_TOKENS - 1}. "
            "Shorten it. Cutting it off would translate only part of what you wrote."
        )
    return ""


def _steps(session: Translator, results: Sequence[Translation], base: Sequence[Translation]) -> str:
    """What the pipeline did to each line, as HTML."""
    blocks = []
    for index, result in enumerate(results):
        changed = "" if result.normalization_changed_input else " (already clean, nothing changed)"
        pieces = "".join(
            f"<li>{html.escape(piece.removeprefix(WORD_START))}</li>"
            for piece in session.subwords(result)
            if piece != WORD_START
        )
        rows = [
            ("Cleaned text", html.escape(result.prepared_source) + changed),
            ("Subwords", f"<ul>{pieces}</ul>"),
        ]
        if base:
            same = " (same as ours)" if base[index].text == result.text else ""
            rows += [
                ("Our LoRA model", html.escape(result.text)),
                ("Original NLLB", html.escape(base[index].text) + same),
            ]
        cells = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in rows)
        blocks.append(f"<dl>{cells}</dl>")
    return "<h2>How it was translated</h2>" + "".join(blocks)


def translate_text(
    session: Translator, text: str, target: Direction, *, compare: bool = False
) -> tuple[str, str, str]:
    """Translate each line of ``text``: the result, a status sentence, and the steps taken.

    Lines go through separately because the model was trained on single
    sentences and drops content when given a paragraph.

    :raises ValueError: with the reason, for text :func:`refusal` rejects.
    """
    if reason := refusal(session, text, target):
        raise ValueError(reason)
    lines = _lines(text)
    results = session.translate(lines, target)
    base = session.translate_with_base(lines, target) if compare else ()
    status = f"Translated in {sum(result.seconds for result in (*results, *base)):.1f} seconds."
    if any(r.generated_tokens >= session.settings.max_new_tokens for r in results):
        status += " The translation reached its length limit and may stop early. Use shorter lines."
    return "\n".join(result.text for result in results), status, _steps(session, results, base)


def model_summary(session: TranslationSession) -> str:
    """Which model produced the text, so nobody credits this project's training for it."""
    model = session.artifacts
    adapter = (
        f"with this project's LoRA adapter {session.adapter['run_id']}"
        if session.adapter
        else "as published, without this project's LoRA adapter"
    )
    return (
        f"Model: {model.repo_id}, {adapter}. Revision {model.revision[:12]}, "
        f"{session.settings.strategy}. "
        "Translations can be wrong, so check them with a speaker."
    )


def _status(message: str) -> str:
    return f'<p role="status">{html.escape(message)}</p>'


def build_page(session: Translator, summary: str, *, comparable: bool = False) -> gr.Blocks:
    import gradio as gr  # noqa: PLC0415

    def labels(name: str) -> tuple[gr.Textbox, gr.Textbox, str, str]:
        chosen = direction(name)
        return (
            gr.Textbox(label=LANGUAGES[chosen.source]),
            gr.Textbox(label=LANGUAGES[chosen.target], value=""),
            _status(READY),
            "",
        )

    def validate(text: str, name: str, _: bool) -> list[dict[str, object]]:
        reason = refusal(session, text, direction(name))
        return [gr.validate(not reason, reason), gr.validate(True, ""), gr.validate(True, "")]

    def submit(text: str, name: str, both: bool) -> tuple[str, str, str]:
        try:
            result, status, steps = translate_text(session, text, direction(name), compare=both)
        except (ValueError, RuntimeError) as error:
            return "", _status(f"Not translated. {error}"), ""
        return result, _status(status), steps

    page: gr.Blocks = gr.Blocks(title="FidelQubee translator", analytics_enabled=False)
    with page:
        gr.HTML(
            f"<h1>Amharic and Afaan Oromoo translator</h1><p>{html.escape(summary)}</p>",
            elem_id="title",
        )
        way = gr.Radio(
            [
                (f"{LANGUAGES[d.source]} to {LANGUAGES[d.target]}", d.name)
                for d in (AMH_TO_GAZ, GAZ_TO_AMH)
            ],
            value=AMH_TO_GAZ.name,
            label="Direction",
            elem_id="direction",
        )
        with gr.Row(elem_id="panes"):
            source = gr.Textbox(
                label=LANGUAGES[AMH_TO_GAZ.source],
                placeholder="One sentence per line",
                lines=7,
                max_lines=14,
                autofocus=True,
            )
            output = gr.Textbox(
                label=LANGUAGES[AMH_TO_GAZ.target],
                lines=7,
                max_lines=14,
                interactive=False,
                buttons=["copy"],
            )
        compare = gr.Checkbox(
            label="Compare with the original NLLB model (takes twice as long)",
            visible=comparable,
            elem_id="compare",
        )
        button = gr.Button("Translate", variant="primary", elem_id="translate")
        status = gr.HTML(_status(READY), elem_id="status")
        steps = gr.HTML(elem_id="steps")
        gr.Examples(
            [list(example) for example in EXAMPLES],
            [source, way],
            label="Try one",
            example_labels=[text for text, _ in EXAMPLES],
            elem_id="examples",
        )

        way.change(
            labels, way, [source, output, status, steps], queue=False, show_progress="hidden"
        )
        gr.on(
            [button.click, source.submit],
            submit,
            [source, way, compare],
            [output, status, steps],
            validator=validate,
            show_progress_on=output,
        )
    page.queue(max_size=8, default_concurrency_limit=1, api_open=False)
    return page


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory")
    parser.add_argument("--beams", type=int, default=2)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    print("loading model, about 10 seconds...", file=sys.stderr, flush=True)
    try:
        session = TranslationSession.load(
            settings=GenerationSettings(num_beams=args.beams),
            threads=args.threads,
            adapter=args.adapter,
        )
    except (ArtifactError, AdapterError) as error:
        print(f"blocked: {error}", file=sys.stderr)
        return 1
    page = build_page(session, model_summary(session), comparable=session.adapter is not None)
    page.launch(
        server_name=HOST,
        server_port=args.port,
        share=False,
        run_history=False,
        ssr_mode=False,
        footer_links=[],
        css=CSS,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
