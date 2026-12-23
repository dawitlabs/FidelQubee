"""Split a line into sentences before it is translated, and only where that is certain.

NLLB-200 was trained on one sentence at a time. Given two or three on one line it
can translate the first well and shorten, merge or drop the rest, so the web page
and the chat translate each sentence on its own and join the translations with a
space.

**A missed boundary costs nothing; a wrong one cuts a sentence in two.** A line
that is not split is translated exactly as it was before this module existed, so
every rule here is narrow and errs towards not splitting:

- Amharic ends a sentence at ``።``, at ``፡፡`` (two word separators, the common
  way to type ``።`` without it on the keyboard), at ``፧`` and ``፨``, and at ``?``
  or ``!`` followed by a space. A Latin ``.`` is never a boundary in Amharic,
  because abbreviations such as ``ዓ.ም.`` use it.
- Afaan Oromoo ends a sentence at ``.``, ``?`` or ``!`` followed by a space and a
  capital letter, a digit or an opening quote, except after an abbreviation
  (``Dr.``, ``Obb.``, ``Jr.``), a single letter or an initialism (``A.L.A.``),
  a number of one or two digits (``1.`` in a list), or an ellipsis.

Closing quotes and brackets stay with the sentence they close.
"""

from __future__ import annotations

import re

from fidelqubee.tokenization.pretrained import AMHARIC

_CLOSERS = "\"'”’»)\\]"

_AMHARIC_END = re.compile(rf"(?:።|፧|፨|፡፡|(?<![A-Za-z])[?!](?=\s))[{_CLOSERS}]*\s*")

_OROMO_END = re.compile(rf"(?P<mark>[.?!]+)[{_CLOSERS}]*\s+(?=[A-ZÀ-Þ0-9\"'“‘«(\[])")

ABBREVIATIONS = frozenset(
    {
        # Titles: Obbo, Aadde, Doktor, Pirofeesar and their English forms.
        "obb",
        "ad",
        "dr",
        "prof",
        "mr",
        "mrs",
        "ms",
        "jr",
        "sr",
        "st",
        "mt",
        # Lakkoofsa (number), fakkeenyaaf (for example), kan kana fakkaatan (etc.).
        "lakk",
        "fkn",
        "kkf",
        "no",
        "inc",
        "ltd",
        "co",
        "vs",
        "km",
    }
)
"""Words that end in a full stop without ending a sentence, compared in lower case."""

_SHORT_NUMBER = re.compile(r"^\d{1,2}$")
_LAST_WORD = re.compile(r"\w+$")
_WORDLIKE = re.compile(r"\w")


def split(text: str, language: str) -> list[str]:
    """The sentences of ``text``, each stripped, in order; ``[text]`` if there is one.

    Joining the result with a space gives back ``text`` with its whitespace
    collapsed at the boundaries, and nothing else changed.
    """
    stripped = text.strip()
    if not stripped:
        return []
    cuts = _amharic_cuts(stripped) if language == AMHARIC else _oromo_cuts(stripped)
    pieces: list[str] = []
    start = 0
    for cut in (*cuts, len(stripped)):
        piece = stripped[start:cut].strip()
        start = cut
        if not piece:
            continue
        if pieces and not _WORDLIKE.search(piece):
            # A quote or bracket left over after a boundary closes the sentence before it.
            pieces[-1] = f"{pieces[-1]} {piece}"
        else:
            pieces.append(piece)
    return pieces


def _amharic_cuts(text: str) -> list[int]:
    return [match.end() for match in _AMHARIC_END.finditer(text) if match.end() < len(text)]


def _oromo_cuts(text: str) -> list[int]:
    cuts = []
    for match in _OROMO_END.finditer(text):
        mark = match.group("mark")
        if mark.startswith(".") and not _ends_sentence(text[: match.start()], mark):
            continue
        cuts.append(match.end())
    return cuts


def _ends_sentence(before: str, mark: str) -> bool:
    """Whether a full stop after ``before`` ends a sentence rather than a word."""
    if mark != ".":
        return False  # an ellipsis, or a stray run of stops
    tail = _LAST_WORD.search(before)
    if tail is None:
        return True  # after a bracket or quote: "(KV62). Next" ends a sentence
    word = tail.group()
    if len(word) == 1 or before[: tail.start()].endswith("."):
        return False  # an initial, or the end of an initialism such as A.L.A.
    if _SHORT_NUMBER.match(word):
        return False
    return word.lower() not in ABBREVIATIONS
