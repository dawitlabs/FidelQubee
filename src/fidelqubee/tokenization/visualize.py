"""Show what a tokenizer did to a sentence, for a person rather than a report.

The assignment asks for subword splits to be visualizable. This produces that
for arbitrary input, across every tokenizer variant Round 04 built, as a terminal
table and a self-contained HTML page.

**What it shows that a token list does not.** The round-trip difference. A
tokenizer's piece list always looks plausible; the question is whether decoding
it returns the sentence, and if not, exactly where it stopped doing so.
:func:`diff_round_trip` reports the first differing character position with its
context, because "round-trip rate 0.9975" in an artifact does not tell anyone
which 0.25% or why.

**Restricted text never appears in a tracked artifact.** The built-in examples
are either synthetic sentences written for this module or drawn from TICO-19,
which is CC0. The two AAU corpora, 79% of the corpus, carry unresolved rights,
so no default example comes from them and the CLI warns when a caller passes
``--from-corpus``. Nothing in ``docs/`` or ``artifacts/`` built by this module
contains a sentence from a licence-unresolved source.
"""

from __future__ import annotations

import html
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer
from fidelqubee.tokenization.evaluation import Candidate

SPECIAL_MARKERS: frozenset[str] = frozenset({"<s>", "</s>", "<pad>", "<unk>", "<mask>", "⁇"})
"""Pieces that are structure rather than text.

Matched by name because a custom SentencePiece model and a Transformers
tokenizer disagree about ids for the same role: the custom models here put unk
at 0 and pad at 3, NLLB puts pad at 1 and unk at 3.
"""

EXAMPLES: tuple[tuple[str, str, str], ...] = (
    (
        "amh_Ethi",
        "ሰላም፣ ጤና ይስጥልኝ።",
        "Synthetic greeting. Exercises the Ethiopic comma and full stop.",
    ),
    (
        "amh_Ethi",
        "የኮሮና ቫይረስ ክትባት COVID-19 ለመከላከል ይረዳል።",
        "Synthetic public-health sentence mixing Fidel with a Latin acronym.",
    ),
    (
        "gaz_Latn",
        "Mannichatti deebi'ee hin dhufne.",
        "Synthetic. Gemination (nn, tt), a hudhaa, and a negated verb.",
    ),
    (
        "gaz_Latn",
        "Lafa laafaa fi badaa baddaa adda baasuu barbaachisa.",
        "Synthetic minimal pairs: vowel length and gemination both distinguish meaning.",
    ),
    (
        "mixed",
        "ሰላም Akkam jirta",
        "Synthetic bilingual input, the Round 10 application's hardest case.",
    ),
)
"""Sentences safe to ship. Every one is synthetic, written for this module."""


@dataclass(frozen=True, slots=True)
class RoundTripDifference:
    """Where decoding stopped reproducing the input.

    :param first_difference_index: character offset, or ``-1`` when the strings
        match. Offsets rather than a diff, because the failures seen here are
        single characters and a context window around the offset is easier to
        read than a hunk.
    """

    identical: bool
    identical_ignoring_whitespace: bool
    first_difference_index: int
    original_context: str
    decoded_context: str
    characters_lost: tuple[str, ...]
    characters_gained: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            "identical": self.identical,
            "identical_ignoring_whitespace": self.identical_ignoring_whitespace,
            "first_difference_index": self.first_difference_index,
            "original_context": self.original_context,
            "decoded_context": self.decoded_context,
            "characters_lost": list(self.characters_lost),
            "characters_gained": list(self.characters_gained),
        }


def diff_round_trip(original: str, decoded: str, window: int = 12) -> RoundTripDifference:
    """Compare a sentence with its decoded form and locate the first divergence."""
    index = -1
    for position, (left, right) in enumerate(zip(original, decoded, strict=False)):
        if left != right:
            index = position
            break
    if index == -1 and len(original) != len(decoded):
        index = min(len(original), len(decoded))

    original_characters = [c for c in original if not c.isspace()]
    decoded_characters = [c for c in decoded if not c.isspace()]
    lost = _missing(original_characters, decoded_characters)
    gained = _missing(decoded_characters, original_characters)

    start = max(0, index - window)
    return RoundTripDifference(
        identical=original == decoded,
        identical_ignoring_whitespace=original_characters == decoded_characters,
        first_difference_index=index,
        original_context=original[start : index + window] if index >= 0 else "",
        decoded_context=decoded[start : index + window] if index >= 0 else "",
        characters_lost=lost,
        characters_gained=gained,
    )


def _missing(left: Sequence[str], right: Sequence[str]) -> tuple[str, ...]:
    """Characters present in ``left`` more often than in ``right``, as a multiset.

    A multiset difference rather than a set difference, so a tokenizer that
    drops one of three identical characters is reported as losing one.
    """
    remainder = Counter(left) - Counter(right)
    return tuple(sorted(remainder.elements()))


@dataclass(frozen=True, slots=True)
class TokenView:
    """One tokenizer's treatment of one sentence, fully described."""

    candidate: str
    original: str
    normalized: str
    normalizer: str
    pieces: tuple[str, ...]
    ids: tuple[int, ...]
    token_count: int
    word_count: int
    character_count: int
    unknown_pieces: tuple[str, ...]
    special_pieces: tuple[str, ...]
    language_pieces: tuple[str, ...]
    decoded: str
    round_trip: RoundTripDifference
    tokens_per_word: float

    def describe(self) -> dict[str, object]:
        return {
            "candidate": self.candidate,
            "original": self.original,
            "normalized": self.normalized,
            "normalizer": self.normalizer,
            "pieces": list(self.pieces),
            "ids": list(self.ids),
            "token_count": self.token_count,
            "word_count": self.word_count,
            "character_count": self.character_count,
            "unknown_pieces": list(self.unknown_pieces),
            "special_pieces": list(self.special_pieces),
            "language_pieces": list(self.language_pieces),
            "decoded": self.decoded,
            "tokens_per_word": self.tokens_per_word,
            "round_trip": self.round_trip.describe(),
        }


def normalize_for(language: str, text: str) -> tuple[str, str]:
    """Apply the project's normalizer for ``language``, naming which one ran.

    ``mixed`` returns the text unchanged: neither normalizer is correct for a
    bilingual sentence, since the Amharic one would not touch the Qubee and the
    Oromo one's hudhaa fold would be applied to Amharic punctuation. The Round
    10 application will have to split by script before normalizing, and that is
    recorded here rather than papered over.
    """
    if language == "amh_Ethi":
        return AmharicNormalizer()(text), "AmharicNormalizer (default profile)"
    if language == "gaz_Latn":
        return OromoNormalizer()(text), "OromoNormalizer (default profile)"
    return text, "none: no single-language normalizer is correct for mixed input"


def view(
    candidate: Candidate,
    language: str,
    text: str,
    *,
    normalize: bool = True,
) -> TokenView:
    """Tokenize one sentence through one candidate and describe everything."""
    normalized, normalizer = normalize_for(language, text) if normalize else (text, "none")
    source = normalized if normalize else text
    pieces = tuple(candidate.pieces(source))
    ids = tuple(candidate.ids(source))
    decoded = candidate.decode(ids)
    words = len(source.split())

    return TokenView(
        candidate=candidate.name,
        original=text,
        normalized=normalized,
        normalizer=normalizer,
        pieces=pieces,
        ids=ids,
        token_count=len(ids),
        word_count=words,
        character_count=len(source),
        unknown_pieces=tuple(p for p in pieces if p in {"<unk>", "⁇"}),
        special_pieces=tuple(p for p in pieces if p in SPECIAL_MARKERS),
        language_pieces=tuple(p for p in pieces if _looks_like_language_code(p)),
        decoded=decoded,
        round_trip=diff_round_trip(source, decoded),
        tokens_per_word=round(len(ids) / words, 3) if words else 0.0,
    )


def _looks_like_language_code(piece: str) -> bool:
    """Whether a piece is an NLLB or mBART language code.

    Shape-based rather than a list lookup: ``amh_Ethi`` and ``en_XX`` are the two
    conventions, and both are an alphabetic run, an underscore and an alphabetic
    run, with no SentencePiece word-start marker.
    """
    if "▁" in piece or piece.count("_") != 1:
        return False
    left, right = piece.split("_")
    return bool(left) and bool(right) and left.isalpha() and right.isalnum()


def render_terminal(views: Sequence[TokenView]) -> str:
    """A fixed-width comparison of several candidates on one sentence."""
    if not views:
        return "no views to render"
    lines = [
        f"input      : {views[0].original}",
        f"normalized : {views[0].normalized}",
        f"normalizer : {views[0].normalizer}",
        f"words      : {views[0].word_count}   characters: {views[0].character_count}",
        "",
    ]
    for token_view in views:
        flags: list[str] = []
        if token_view.unknown_pieces:
            flags.append(f"UNKNOWN x{len(token_view.unknown_pieces)}")
        if not token_view.round_trip.identical:
            flags.append("ROUND-TRIP DIFFERS")
        if token_view.round_trip.characters_lost:
            flags.append(f"LOST {''.join(token_view.round_trip.characters_lost)}")
        lines.append(
            f"  {token_view.candidate:28} {token_view.token_count:4} tokens  "
            f"{token_view.tokens_per_word:5.2f} tok/word  {'  '.join(flags)}"
        )
        lines.append(f"    pieces : {' | '.join(token_view.pieces)}")
        lines.append(f"    ids    : {' '.join(str(i) for i in token_view.ids)}")
        if not token_view.round_trip.identical:
            lines.append(
                f"    decoded: {token_view.decoded!r} "
                f"(first difference at index "
                f"{token_view.round_trip.first_difference_index})"
            )
        lines.append("")
    return "\n".join(lines)


def _piece_class(piece: str) -> str:
    if piece in {"<unk>", "⁇"}:
        return "unk"
    if piece in SPECIAL_MARKERS:
        return "special"
    if _looks_like_language_code(piece):
        return "lang"
    return "piece"


def _codepoints(text: str) -> str:
    return " ".join(
        f"U+{ord(c):04X} {unicodedata.name(c, 'UNNAMED')}" for c in text if not c.isspace()
    )


def render_html(
    grouped: Sequence[tuple[str, str, Sequence[TokenView]]],
    *,
    title: str = "FidelQubee tokenizer visualization",
    footnote: str = "",
) -> str:
    """A self-contained HTML page comparing candidates across several sentences.

    :param grouped: ``(language, note, views)`` per input sentence.

    No external stylesheet, no script, no font download: the page has to open
    from the filesystem on a machine with no network, and Ethiopic rendering
    falls back to whatever the reader has installed. The font stack names Noto
    Sans Ethiopic first because that is what renders Fidel correctly on Linux.
    """
    rows: list[str] = []
    for language, note, views in grouped:
        if not views:
            continue
        head = views[0]
        rows.append(
            f"<section><h2>{html.escape(head.original)}</h2>"
            f'<p class="meta"><span class="tag">{html.escape(language)}</span> '
            f"{html.escape(note)}</p>"
            f'<table class="facts">'
            f"<tr><th>normalized</th><td>{html.escape(head.normalized)}</td></tr>"
            f"<tr><th>normalizer</th><td>{html.escape(head.normalizer)}</td></tr>"
            f"<tr><th>words / characters</th>"
            f"<td>{head.word_count} / {head.character_count}</td></tr>"
            f'<tr><th>codepoints</th><td class="cp">'
            f"{html.escape(_codepoints(head.normalized))}</td></tr>"
            f"</table>"
        )
        for token_view in views:
            pieces = "".join(
                f'<span class="{_piece_class(p)}" title="id {i}">{html.escape(p)}</span>'
                for p, i in zip(token_view.pieces, token_view.ids, strict=False)
            )
            trip = token_view.round_trip
            if trip.identical:
                verdict = '<span class="ok">round-trip exact</span>'
            elif trip.identical_ignoring_whitespace:
                verdict = '<span class="warn">round-trip differs in whitespace only</span>'
            else:
                lost = html.escape("".join(trip.characters_lost)) or "none"
                verdict = (
                    f'<span class="bad">round-trip differs at index '
                    f"{trip.first_difference_index}; characters lost: {lost}</span>"
                )
            rows.append(
                f'<div class="cand"><h3>{html.escape(token_view.candidate)}'
                f'<span class="count">{token_view.token_count} tokens, '
                f"{token_view.tokens_per_word} per word</span></h3>"
                f'<div class="pieces">{pieces}</div>'
                f'<p class="ids">{" ".join(str(i) for i in token_view.ids)}</p>'
                f'<p class="verdict">{verdict}</p></div>'
            )
        rows.append("</section>")

    body = "\n".join(rows)
    note = f'<p class="footnote">{html.escape(footnote)}</p>' if footnote else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.6 ui-sans-serif, system-ui, sans-serif; margin: 0 auto;
         max-width: 68rem; padding: 2rem 1.25rem 4rem; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 .25rem; }}
  .lede {{ color: #666; margin: 0 0 2.5rem; max-width: 46rem; }}
  section {{ border-top: 1px solid #d8d8d8; padding-top: 1.75rem; margin-top: 2rem; }}
  h2 {{ font-size: 1.2rem; margin: 0 0 .4rem;
        font-family: "Noto Sans Ethiopic", ui-sans-serif, sans-serif; }}
  .meta {{ color: #666; margin: 0 0 1rem; font-size: .9rem; }}
  .tag {{ background: #eceff3; border-radius: 3px; padding: .1rem .4rem;
          font: 600 .78rem ui-monospace, monospace; margin-right: .5rem; }}
  table.facts {{ border-collapse: collapse; margin-bottom: 1.5rem; width: 100%; }}
  table.facts th {{ text-align: left; width: 11rem; vertical-align: top;
                    font-weight: 600; color: #555; padding: .25rem .75rem .25rem 0;
                    font-size: .85rem; }}
  table.facts td {{ padding: .25rem 0; font-family: "Noto Sans Ethiopic",
                    ui-sans-serif, sans-serif; }}
  td.cp {{ font: .75rem/1.5 ui-monospace, monospace; color: #666; }}
  .cand {{ margin-bottom: 1.5rem; }}
  .cand h3 {{ font: 600 .85rem ui-monospace, monospace; margin: 0 0 .5rem;
              display: flex; justify-content: space-between; gap: 1rem; }}
  .count {{ font-weight: 400; color: #666; }}
  .pieces {{ display: flex; flex-wrap: wrap; gap: 3px; margin-bottom: .5rem; }}
  .pieces span {{ font-family: "Noto Sans Ethiopic", ui-monospace, monospace;
                  font-size: .85rem; padding: .15rem .4rem; border-radius: 3px;
                  border: 1px solid #c9d3df; background: #f2f6fb; }}
  .pieces .unk {{ border-color: #c0392b; background: #fdecea; color: #a33; }}
  .pieces .special {{ border-color: #999; background: #efefef; color: #555; }}
  .pieces .lang {{ border-color: #2e7d32; background: #e8f5e9; color: #1b5e20;
                   font-weight: 600; }}
  .ids {{ font: .72rem/1.5 ui-monospace, monospace; color: #777; margin: 0 0 .35rem;
          word-break: break-all; }}
  .verdict {{ margin: 0; font-size: .82rem; }}
  .ok {{ color: #1b5e20; }} .warn {{ color: #8a6d00; }} .bad {{ color: #b3261e; }}
  .footnote {{ border-top: 1px solid #d8d8d8; color: #666; font-size: .82rem;
               margin-top: 3rem; padding-top: 1rem; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #14161a; color: #e6e6e6; }}
    .lede, .meta, .count, td.cp, .ids, .footnote, table.facts th {{ color: #9aa0a6; }}
    section, .footnote {{ border-color: #2c3038; }}
    .tag {{ background: #23262d; }}
    .pieces span {{ background: #1b2026; border-color: #39414d; }}
    .pieces .unk {{ background: #3a1d1a; border-color: #7a3a32; color: #ff9b8f; }}
    .pieces .special {{ background: #24262b; border-color: #41454d; color: #a8adb5; }}
    .pieces .lang {{ background: #17301b; border-color: #2f6336; color: #8fd99a; }}
    .ok {{ color: #8fd99a; }} .warn {{ color: #e2c05a; }} .bad {{ color: #ff9b8f; }}
  }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="lede">Every sentence below is synthetic or CC0. Green pieces are
language tokens, grey are structural, red are unknown. Hover a piece for its id.
A token count is a cost, not a quality score.</p>
{body}
{note}
</body>
</html>
"""
