"""Translate in the browser, on this machine only.

    make web                                    http://127.0.0.1:7860, through this
                                                project's LoRA adapter if it is here
    translate_web.py                            the published checkpoint

The page is served to 127.0.0.1 and nowhere else. Nothing typed into it is
stored; a recording and the spoken translation are kept as temporary files for
five minutes at most. Gradio's telemetry, run history and share links are
switched off.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fidelqubee.inference import sentences
from fidelqubee.inference.artifacts import ArtifactError
from fidelqubee.inference.recognition import (
    RecognizerUnavailableError,
    Transcriber,
    UnsureError,
)
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    GAZ_TO_AMH,
    INT8,
    LENGTH_RATIO,
    MAX_INPUT_TOKENS,
    NO_REPEAT_NGRAM,
    PUNCTUATED,
    Direction,
    GenerationSettings,
    Preparation,
    Translation,
    TranslationSession,
    direction,
)
from fidelqubee.inference.speech import Speaker, VoiceUnavailableError
from fidelqubee.training.adapter import AdapterError

if TYPE_CHECKING:
    import gradio as gr

    from fidelqubee.inference.recognition import Recording

HOST = "127.0.0.1"
KEEP_AUDIO = (300, 300)
"""Check every 300 seconds, and delete recordings and spoken audio older than 300 seconds."""
LANGUAGES = {AMH_TO_GAZ.source: "Amharic", GAZ_TO_AMH.source: "Afaan Oromoo"}
EXAMPLES = (("ሰላም ለሁላችሁ", AMH_TO_GAZ.name), ("Akkam jirtu?", GAZ_TO_AMH.name))
WORD_START = "\u2581"
SPECIAL = re.compile(r"^(<[^>]+>|[a-z]{3}_[A-Z][a-z]{3})$")
READY = "Type a sentence, or several, then press Translate."
TYPE, SPEAK = "type", "speak"
"""Which input tab is open, so the Translate button knows what to translate."""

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
#steps h3 {{ font-size: 17px; font-weight: 600; margin: 0; color: var(--ink); }}
#steps > h3 {{ margin: 20px 0 8px; }}
#steps ol.cards {{ list-style: none; margin: 12px 0 20px; padding: 0; display: grid; gap: 28px; }}
#steps ol.cards > li.card {{ position: relative; display: block; margin: 0; padding: 18px 20px;
  border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 10px;
  background: var(--surface); }}
#steps ol.cards > li.card + li.card::before {{ content: "↓"; position: absolute; top: -27px;
  left: 28px; font-size: 20px; line-height: 26px; color: var(--accent); }}
#steps .head {{ display: flex; gap: 14px; align-items: flex-start; }}
#steps .badge {{ flex: none; display: grid; place-items: center; width: 34px; height: 34px;
  border-radius: 50%; background: var(--accent); color: var(--on-accent); font-size: 17px;
  font-weight: 700; }}
#steps .summary {{ font-size: 15px; line-height: 1.45; margin: 2px 0 0; color: var(--quiet); }}
#steps .body {{ margin: 12px 0 0 48px; }}
#steps .text {{ font-size: 20px; line-height: 1.5; margin: 0; color: var(--ink);
  overflow-wrap: anywhere; }}
#steps .before {{ font-size: 15px; margin: 0 0 4px; color: var(--quiet);
  overflow-wrap: anywhere; }}
#steps .result {{ margin-top: 10px; font-weight: 600; }}
#steps details {{ margin: 14px 0 0 48px; }}
#steps summary {{ cursor: pointer; width: fit-content; font-size: 15px; font-weight: 600;
  color: var(--accent); }}
#steps .explain {{ margin-top: 8px; padding: 12px 16px; border-radius: 8px;
  background: var(--page); font-size: 15px; line-height: 1.6; color: var(--ink); }}
#steps .explain p {{ margin: 0 0 8px; }}
#steps .explain p:last-child {{ margin: 0; }}
#steps ul.rules {{ display: block; margin: 0 0 8px; }}
#steps ul.rules li {{ border: 0; padding: 2px 0; background: none; color: var(--quiet); }}
#steps ul.rules li.hit {{ color: var(--ink); font-weight: 600; }}
#steps ul.split {{ display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 10px; }}
#steps ul.split li {{ border: 0; padding: 0; background: none; font-size: 16px;
  color: var(--quiet); }}
#steps ul.split b {{ color: var(--ink); }}
#steps ul.chips {{ margin-top: 4px; }}
#steps ul.chips li {{ display: flex; flex-direction: column; align-items: center;
  padding: 3px 9px; font-size: 17px; }}
#steps ul.chips small {{ font-size: 12px; color: var(--quiet);
  font-variant-numeric: tabular-nums; }}
#steps ul.chips li.special {{ border-style: dashed; color: var(--accent); }}
#voice {{ align-items: center; gap: 16px; }}
#input-mode button[role="tab"], #output-mode button[role="tab"] {{ font-size: 16px;
  min-height: 40px; }}
#microphone {{ min-height: 236px; }}
#speak-hint .hint {{ font-size: 15px; line-height: 1.5; margin: 8px 0 0; color: var(--quiet); }}
#listen {{ flex: none; width: auto; min-width: 220px; min-height: 48px; font-size: 17px;
  border-radius: 8px; border: 1px solid var(--accent); background: var(--surface);
  color: var(--ink); }}
#examples .label svg {{ display: none; }}
#examples .label {{ font-size: 15px; color: var(--quiet); }}
#examples button {{ min-height: 44px; padding-inline: 16px; font-size: 17px; border-radius: 8px;
  border: 1px solid var(--line); background: var(--surface); color: var(--ink); }}
@media (hover: hover) {{ #translate:hover {{ background: var(--accent-strong); }} }}
@media (max-width: 480px) {{
  .gradio-container main.app {{ padding: 24px 16px !important; }}
  #translate, #direction label, #listen {{ width: 100%; }}
  #steps dl > div {{ grid-template-columns: 1fr; gap: 2px; }}
  #steps .body, #steps details {{ margin-left: 0; }}
}}
"""


class Translator(Protocol):
    """What the page needs from a :class:`TranslationSession`."""

    settings: GenerationSettings
    preparation: Preparation

    def count_tokens(self, text: str, language: str) -> int: ...

    def translate(self, texts: Sequence[str], target: Direction) -> tuple[Translation, ...]: ...

    def translate_with_base(
        self, texts: Sequence[str], target: Direction
    ) -> tuple[Translation, ...]: ...

    def tokens(self, ids: Sequence[int]) -> tuple[str, ...]: ...

    @property
    def vocabulary_size(self) -> int: ...


class Narrator(Protocol):
    """What the page needs from a :class:`Speaker`."""

    def speak(self, text: str, language: str) -> tuple[int, object]: ...


class Listener(Protocol):
    """What the page needs from a :class:`Transcriber`."""

    def transcribe(self, rate: int, samples: Recording, language: str) -> str: ...


def hear(
    listener: Listener, recording: tuple[int, Recording] | None, name: str
) -> tuple[str, str, bool]:
    """What was said in the source language: the text, a status line, and whether it is sure.

    A guess is returned, not translated, so the user can check it first.
    """
    source = direction(name).source
    if recording is None:
        return (
            "",
            _status(
                f"Record a sentence in {LANGUAGES[source]}, then press Stop to finish "
                "the recording."
            ),
            False,
        )
    rate, samples = recording
    try:
        text = listener.transcribe(rate, samples, source)
    except UnsureError as guess:
        return (
            guess.heard,
            _status(
                f"Not sure this was heard right: {guess.heard}. Check it in the Type "
                "tab, correct it if needed, and press Translate."
            ),
            False,
        )
    except (ValueError, RecognizerUnavailableError) as error:
        return "", _status(f"Not heard. {error}"), False
    return text, _status(f"Heard: {text}"), True


def translate_speech(
    session: Translator,
    listener: Listener,
    recording: tuple[int, Recording] | None,
    name: str,
    *,
    compare: bool = False,
) -> tuple[str, str, str, str]:
    """Hear a recording, then translate what was heard: source, result, status, steps."""
    text, heard, sure = hear(listener, recording, name)
    if not sure:
        return text, "", heard, ""
    try:
        result, status, steps = translate_text(session, text, direction(name), compare=compare)
    except (ValueError, RuntimeError) as error:
        return text, "", _status(f"Heard: {text}. Not translated. {error}"), ""
    return text, result, _status(f"Heard: {text}. {status}"), steps


def listen(speaker: Narrator, text: str, name: str) -> tuple[tuple[int, object] | None, str]:
    """Read the translation aloud in the target language: the audio and a status line."""
    target = direction(name).target
    try:
        audio = speaker.speak(text, target)
    except (ValueError, VoiceUnavailableError) as error:
        return None, _status(f"Not read aloud. {error}")
    how = (
        "romanized with uroman, then read by Meta's MMS Amharic voice"
        if target == AMH_TO_GAZ.source
        else "read by Meta's MMS Oromo voice"
    )
    return audio, _status(f"The {LANGUAGES[target]} translation, {how}.")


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


def _chips(session: Translator, ids: Sequence[int]) -> str:
    """Each token as a chip: the vocabulary piece above, its id below."""
    chips = []
    for token, piece in zip(ids, session.tokens(ids), strict=True):
        special = ' class="special"' if SPECIAL.match(piece) else ""
        chips.append(f"<li{special}>{html.escape(piece)}<small>{token}</small></li>")
    return f'<ul class="chips">{"".join(chips)}</ul>'


def _words(pieces: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Group subword pieces back into the words they spell, skipping special tokens."""
    words: list[tuple[str, list[str]]] = []
    for piece in pieces:
        if SPECIAL.match(piece):
            continue
        if piece.startswith(WORD_START) or not words:
            words.append((piece.removeprefix(WORD_START), [piece]))
        else:
            word, parts = words[-1]
            words[-1] = (word + piece, [*parts, piece])
    return words


def _split(pieces: Sequence[str], *, joining: bool) -> str:
    """Each word beside its pieces: word = a + b while tokenizing, a + b → word after."""
    rows = []
    for word, parts in _words(pieces):
        joined = " + ".join(html.escape(part) for part in parts)
        shown = html.escape(word)
        rows.append(
            f"<li>{joined} → <b>{shown}</b></li>"
            if joining
            else f"<li><b>{shown}</b> = {joined}</li>"
        )
    return f'<ul class="split">{"".join(rows)}</ul>'


def _card(number: int, title: str, summary: str, body: str, explanation: str) -> str:
    return (
        f'<li class="card"><div class="head"><span class="badge">{number}</span>'
        f'<div><h3>{title}</h3><p class="summary">{html.escape(summary)}</p></div></div>'
        f'<div class="body">{body}</div>'
        f"<details><summary>How this step works</summary>"
        f'<div class="explain">{explanation}</div></details></li>'
    )


def _input_card(result: Translation, language: str) -> str:
    words = len(result.source.split())
    return _card(
        1,
        "Input",
        f"{len(result.source)} characters, {words} {'word' if words == 1 else 'words'} "
        f"of {language}.",
        f'<p class="text">{html.escape(result.source)}</p>',
        "<p>This is exactly what you typed. The page sends each sentence to the model on "
        "its own, because NLLB was trained on single sentences and can drop part of a "
        "paragraph. A line is split only where a sentence certainly ends: at ። or ፡፡ in "
        "Amharic, and at a full stop, ? or ! before a capital letter in Afaan Oromoo, "
        "but not after an abbreviation such as Dr. Everything runs on this computer: "
        "nothing you type is stored or sent anywhere.</p>",
    )


def _normalize_card(session: Translator, result: Translation, language: str) -> str:
    rules = session.preparation.rules(language)
    audit = session.preparation.audit(result.source, language)
    edits = audit.edits_by_rule()
    changed = [rule for rule in rules if edits.get(rule.name)]
    if not rules:
        summary = "Switched off for this model: the text goes on as typed."
    elif changed:
        summary = f"{len(changed)} of {len(rules)} rules changed the text."
    else:
        summary = f"Already clean: none of the {len(rules)} rules changed anything."
    body = f'<p class="text">{html.escape(result.prepared_source)}</p>'
    if audit.changed:
        body = f'<p class="before">Before: {html.escape(result.source)}</p>' + body
    listed = "".join(
        f'<li class="hit">✓ {html.escape(rule.description)}: '
        f"{edits[rule.name]} {'change' if edits[rule.name] == 1 else 'changes'}</li>"
        if edits.get(rule.name)
        else f"<li>– {html.escape(rule.description)}: nothing to change</li>"
        for rule in rules
    )
    if language == GAZ_TO_AMH.source:
        kept = (
            "Vowel length and doubled letters are never changed: lafa and laafaa are "
            "different words, so changing them would change the meaning."
        )
    else:
        kept = (
            "Letters that sound alike, such as ሠ and ሰ, are kept as written, because "
            "NLLB learned Amharic spelled that way."
        )
    explanation = (
        "<p>Text typed on phones or copied from the web mixes look-alike characters: "
        "curly and straight apostrophes, double spaces, invisible characters, and two "
        "Unicode forms of the same letter. Normalization turns each into one form, so "
        "the model sees text like the text it learned from. The rules run in this "
        "order:</p>"
        + (f'<ul class="rules">{listed}</ul>' if rules else "<p>No rules run for this model.</p>")
        + f"<p>{html.escape(kept)}</p>"
    )
    if not rules:
        explanation = "<p>Normalization is switched off for this model.</p>"
    return _card(2, "Normalize", summary, body, explanation)


def _tokenize_card(session: Translator, result: Translation, language: str, code: str) -> str:
    pieces = session.tokens(result.input_ids)
    words = _words(pieces)
    subwords = result.input_tokens - 2
    summary = (
        f"{len(words)} {'word' if len(words) == 1 else 'words'} became {subwords} "
        f"{'piece' if subwords == 1 else 'pieces'}, plus 2 special tokens: "
        f"{result.input_tokens} tokens in all."
    )
    explanation = (
        "<p>The model cannot read letters or words, only numbers. NLLB's tokenizer "
        f"(SentencePiece) has a vocabulary of {session.vocabulary_size:,} pieces shared by "
        "200 languages. A common word is one piece; a rarer word is split into smaller "
        "pieces the vocabulary has. ▁ marks where a word starts, and the number under "
        "each piece is its id: its row in that vocabulary.</p>"
        f"<p>The first token, <b>{code}</b>, tells the model the text is {language}. "
        "The last, <b>&lt;/s&gt;</b>, marks the end. Dashed boxes are these special "
        "tokens.</p>"
    )
    body = _chips(session, result.input_ids) + _split(pieces, joining=False)
    return _card(3, "Tokenize", summary, body, explanation)


def _translate_card(session: Translator, result: Translation, language: str, code: str) -> str:
    beams = session.settings.num_beams
    search = (
        "It takes the most likely piece each time (greedy search)."
        if beams == 1
        else f"It uses beam search: at every step it keeps the {beams} most likely "
        "unfinished translations and returns the best finished one."
    )
    summary = (
        f"{result.generated_tokens} tokens written one at a time in "
        f"{result.seconds:.1f} seconds, then joined into {language} text."
    )
    explanation = (
        "<p>The model has two halves. The <b>encoder</b> reads all the input tokens at "
        "once. The <b>decoder</b> then writes the translation one token at a time, each "
        f"time choosing from all {session.vocabulary_size:,} pieces. {search}</p>"
        f"<p>It starts from <b>&lt;/s&gt;</b>, and the next token is forced to be "
        f"<b>{code}</b>. That forced token is what makes the output {language} and not "
        "another of NLLB's 200 languages. It stops when it writes &lt;/s&gt; again.</p>"
        "<p>Last, the pieces are joined back into words: each ▁ becomes a space.</p>"
    )
    body = (
        _chips(session, result.generated_ids)
        + _split(session.tokens(result.generated_ids), joining=True)
        + f'<p class="text result">{html.escape(result.text)}</p>'
    )
    return _card(4, "Translate", summary, body, explanation)


def _stages(session: Translator, result: Translation) -> str:
    """The four steps one line went through, with the values the model actually used."""
    way = direction(result.direction_name)
    source, target = LANGUAGES[way.source], LANGUAGES[way.target]
    cards = (
        _input_card(result, source),
        _normalize_card(session, result, way.source),
        _tokenize_card(session, result, source, way.source),
        _translate_card(session, result, target, way.target),
    )
    return f'<ol class="cards">{"".join(cards)}</ol>'


def _steps(
    session: Translator,
    results: Sequence[Translation],
    base: Sequence[Translation],
    labels: Sequence[str],
) -> str:
    """What the pipeline did to each sentence, as HTML, under its label."""
    blocks = []
    for index, result in enumerate(results):
        heading = f"<h3>{html.escape(labels[index])}</h3>" if labels[index] else ""
        block = heading + _stages(session, result)
        if base:
            same = " (same as ours)" if base[index].text == result.text else ""
            rows = [
                ("Our LoRA model", html.escape(result.text)),
                ("Original NLLB", html.escape(base[index].text) + same),
            ]
            cells = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in rows)
            block += f"<dl>{cells}</dl>"
        blocks.append(block)
    return "<h2>How it was translated</h2>" + "".join(blocks)


def translate_text(
    session: Translator, text: str, target: Direction, *, compare: bool = False
) -> tuple[str, str, str]:
    """Translate each sentence of ``text``: the result, a status sentence, and the steps taken.

    Each line is split into sentences (:mod:`fidelqubee.inference.sentences`),
    because the model was trained on single sentences and drops content when
    given several at once. Every sentence goes into one batch, and each line's
    translations are joined with a space, so the output has the input's lines.

    :raises ValueError: with the reason, for text :func:`refusal` rejects.
    """
    if reason := refusal(session, text, target):
        raise ValueError(reason)
    lines = [sentences.split(line, target.source) for line in _lines(text)]
    flat = [sentence for line in lines for sentence in line]
    results = session.translate(flat, target)
    base = session.translate_with_base(flat, target) if compare else ()
    status = f"Translated in {sum(result.seconds for result in (*results, *base)):.1f} seconds."
    if any(r.reached_limit(session.settings.max_new_tokens) for r in results):
        status += " The translation reached its length limit and may stop early. Use shorter lines."
    output: list[str] = []
    labels: list[str] = []
    start = 0
    for number, line in enumerate(lines, 1):
        output.append(" ".join(r.text for r in results[start : start + len(line)]))
        start += len(line)
        labels += [
            f"Line {number}, sentence {index}" if len(line) > 1 else f"Line {number}"
            for index in range(1, len(line) + 1)
        ]
    if len(flat) == 1:
        labels = [""]
    return "\n".join(output), status, _steps(session, results, base, labels)


def model_summary(session: TranslationSession) -> str:
    """Which model produced the text, so nobody credits this project's training for it."""
    model = session.artifacts
    adapter = (
        f"with this project's LoRA adapter {session.adapter['run_id']}"
        if session.adapter
        else "as published, without this project's LoRA adapter"
    )
    weights = (
        "weights stored in 8 bits for speed"
        if session.weights == INT8
        else "full-precision weights"
    )
    return (
        f"Model: {model.repo_id}, {adapter}. Revision {model.revision[:12]}, "
        f"{session.settings.strategy}, {weights}. "
        "Translations can be wrong, so check them with a speaker."
    )


def _status(message: str) -> str:
    return f'<p role="status">{html.escape(message)}</p>'


def _plain(status: str) -> str:
    """A status line as plain text, for a pop-up."""
    return html.unescape(re.sub(r"<[^>]+>", "", status))


def build_page(
    session: Translator,
    summary: str,
    *,
    comparable: bool = False,
    speaker: Narrator | None = None,
    listener: Listener | None = None,
) -> gr.Blocks:
    import gradio as gr  # noqa: PLC0415

    def labels(name: str) -> tuple[gr.Textbox, gr.Textbox, str, str, gr.Audio]:
        chosen = direction(name)
        return (
            gr.Textbox(label=LANGUAGES[chosen.source]),
            gr.Textbox(label=LANGUAGES[chosen.target], value=""),
            _status(READY),
            "",
            gr.Audio(label=f"Speak {LANGUAGES[chosen.source]}", value=None),
        )

    def validate(
        text: str, _recording: object, mode: str, name: str, _both: bool
    ) -> list[dict[str, object]]:
        # A spoken sentence is checked after it is heard, not before.
        reason = "" if mode == SPEAK else refusal(session, text, direction(name))
        return [gr.validate(not reason, reason)] + [gr.validate(True, "")] * 4

    def submit(
        text: str,
        recording: tuple[int, Recording] | None,
        mode: str,
        name: str,
        both: bool,
    ) -> tuple[str, str, str, str, gr.Tabs, str]:
        if mode == SPEAK:
            return spoken(recording, name, both)
        try:
            result, status, steps = translate_text(session, text, direction(name), compare=both)
        except (ValueError, RuntimeError) as error:
            return text, "", _status(f"Not translated. {error}"), "", gr.Tabs(), mode
        return text, result, _status(status), steps, gr.Tabs(), mode

    def spoken(
        recording: tuple[int, Recording] | None, name: str, both: bool
    ) -> tuple[str, str, str, str, gr.Tabs, str]:
        if listener is None:
            return "", "", _status("Speech input is not available."), "", gr.Tabs(), SPEAK
        heard, result, status, steps = translate_speech(
            session, listener, recording, name, compare=both
        )
        if result:
            return heard, result, status, steps, gr.Tabs(), SPEAK
        # Nothing translated: say why where it cannot be missed, and if words
        # were heard, open them in the Type tab to be checked and corrected.
        gr.Warning(_plain(status))
        if heard:
            return heard, "", status, "", gr.Tabs(selected=TYPE), TYPE
        return heard, "", status, "", gr.Tabs(), SPEAK

    # Gradio keeps every recording and every spoken translation as a temporary
    # file. Delete each one five minutes after it is made, and all of them when
    # the page restarts, so no recording outlives its use.
    page: gr.Blocks = gr.Blocks(
        title="FidelQubee translator", analytics_enabled=False, delete_cache=KEEP_AUDIO
    )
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
            with gr.Column(elem_id="input"), gr.Tabs(elem_id="input-mode") as input_mode:
                with gr.Tab("⌨️ Type", id=TYPE, elem_id="type-tab") as type_tab:
                    source = gr.Textbox(
                        label=LANGUAGES[AMH_TO_GAZ.source],
                        placeholder="One sentence per line",
                        lines=7,
                        max_lines=14,
                        autofocus=True,
                    )
                with gr.Tab(
                    "🎤 Speak", id=SPEAK, elem_id="speak-tab", visible=listener is not None
                ) as speak_tab:
                    microphone = gr.Audio(
                        sources=["microphone", "upload"],
                        type="numpy",
                        label=f"Speak {LANGUAGES[AMH_TO_GAZ.source]}",
                        elem_id="microphone",
                    )
                    gr.HTML(
                        '<p class="hint">Press record, say one or two sentences, then '
                        "press <b>Stop</b> (not Pause). Leave a moment of silence before "
                        "and after. What was heard appears in the Type tab and is "
                        "translated; if it is unsure, it waits there for you to check.</p>",
                        elem_id="speak-hint",
                    )
            # A single tab over the output matches the Type and Speak tabs over the
            # input, so the two boxes start on the same line.
            with (
                gr.Column(elem_id="result"),
                gr.Tabs(elem_id="output-mode"),
                gr.Tab("📄 Translation", elem_id="translation-tab"),
            ):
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
        if speaker is not None:
            with gr.Row(elem_id="voice"):
                speak = gr.Button("🔊 Listen to the translation", elem_id="listen")
                audio = gr.Audio(
                    label="Spoken translation",
                    type="numpy",
                    interactive=False,
                    autoplay=True,
                    elem_id="audio",
                )
            speak.click(
                lambda text, name: listen(speaker, text, name),
                [output, way],
                [audio, status],
                show_progress_on=audio,
            )
            output.change(lambda _: None, output, audio, queue=False, show_progress="hidden")
        steps = gr.HTML(elem_id="steps")
        gr.Examples(
            [list(example) for example in EXAMPLES],
            [source, way],
            label="Try one",
            example_labels=[text for text, _ in EXAMPLES],
            elem_id="examples",
        )

        way.change(
            labels,
            way,
            [source, output, status, steps, microphone],
            queue=False,
            show_progress="hidden",
        )
        # Translate uses whichever tab is open: the typed text or the recording.
        mode = gr.State(TYPE)
        type_tab.select(lambda: TYPE, None, mode, queue=False, show_progress="hidden")
        speak_tab.select(lambda: SPEAK, None, mode, queue=False, show_progress="hidden")
        gr.on(
            [microphone.stop_recording, microphone.upload],
            spoken,
            [microphone, way, compare],
            [source, output, status, steps, input_mode, mode],
            show_progress_on=output,
        )
        gr.on(
            [button.click, source.submit],
            submit,
            [source, microphone, mode, way, compare],
            [source, output, status, steps, input_mode, mode],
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
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="keep the weights in 32 bits: slower, and the numbers every report measured",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="hide speech input and the button that reads translations aloud",
    )
    args = parser.parse_args(argv)

    print("loading model, about 15 seconds...", file=sys.stderr, flush=True)
    try:
        session = TranslationSession.load(
            settings=GenerationSettings(
                num_beams=args.beams,
                length_ratio=LENGTH_RATIO,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
            ),
            preparation=PUNCTUATED,
            threads=args.threads,
            adapter=args.adapter,
            quantize=not args.full_precision,
        )
    except (ArtifactError, AdapterError) as error:
        print(f"blocked: {error}", file=sys.stderr)
        return 1
    if session.quantization_note:
        print(f"full precision: {session.quantization_note}", file=sys.stderr)
    # The first translation in a process is the slowest; do it before anyone waits.
    print("warming up the model...", file=sys.stderr, flush=True)
    session.warm()
    speaker = None if args.no_voice else Speaker()
    listener = None if args.no_voice else Transcriber()
    # Loading the voices, the romanizer and the recognizer takes about a minute.
    # The page opens only after it, so a first recording never waits on a load.
    # One after the other: loading two models at once in threads could hang.
    if speaker is not None and listener is not None:
        print("loading the voices, about 15 seconds...", file=sys.stderr, flush=True)
        speaker.warm()
        print("loading the speech recognizer, about a minute...", file=sys.stderr, flush=True)
        listener.warm()
    page = build_page(
        session,
        model_summary(session),
        comparable=session.adapter is not None,
        speaker=speaker,
        listener=listener,
    )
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
