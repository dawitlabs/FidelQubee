"""Record annotation and quality filtering stages.

Normalization and language identification annotate records; the filters flag
them. All three are here because they share the per-stage counting contract in
:class:`StageCounts`, and none of them ever removes a record.

Quality filters flag records rather than deleting them.

**Nothing is silently dropped.** Each rule attaches a
:class:`~fidelqubee.collection.schema.Flag` and the record continues through the
pipeline carrying it, so a filtering decision can be reviewed, counted and
reversed by changing a threshold rather than by re-acquiring the corpus.
Uncertain records are quarantined; only records whose defect is unambiguous (an
empty side, for instance) are excluded.

Every threshold lives in :class:`FilterConfig` so that the configuration used
for a run can be recorded next to its outputs, and so that filtering precision
can be assessed against real samples rather than argued about.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from fidelqubee.collection.langid import (
    AMHARIC as LID_AMHARIC,
)
from fidelqubee.collection.langid import (
    OROMO as LID_OROMO,
)
from fidelqubee.collection.langid import (
    LanguageIdentifier,
    script_profile,
)
from fidelqubee.collection.schema import Flag, ParallelRecord, Split
from fidelqubee.normalization import AmharicNormalizer, OromoNormalizer

_MARKUP = re.compile(r"</?[a-zA-Z][^>]{0,200}>|&(?:[a-zA-Z]{2,10}|#\d{2,5});")
_URL = re.compile(r"https?://|www\.[a-z0-9-]+\.|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}")
_REPLACEMENT_CHAR = "�"
_DIGITS = re.compile(r"\d+")
_CONTROL_ALLOWED = frozenset({"\t", "\n", "\r"})

_MOJIBAKE = re.compile(
    "[\u00c3\u00c2\u00e2]"
    "[\u0080-\u00bf\u20ac\u201a\u0192\u201e\u2026\u2020\u2021\u02c6"
    "\u2030\u0160\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u2022"
    "\u2013\u2014\u02dc\u2122\u0161\u203a\u0153\u017e\u0178]"
)
"""UTF-8 text that was decoded as Latin-1 or CP1252 and re-encoded.

A multi-byte UTF-8 sequence misread that way becomes a lead byte rendered as
``\u00c3``, ``\u00c2`` or ``\u00e2`` followed by the continuation byte rendered
either in U+0080..U+00BF (Latin-1) or as one of CP1252's printable high
characters. Matching that two-character shape rather than a list of known
strings catches the whole class.

Measured on the built corpus: 4 TICO-19 records match (for example
``\u12eb\u120d\u1206\u1290\u00e2\u20ac``), and no AAU record matches.
"""

_BYTES_LITERAL = re.compile(r"(?:^|(?<=[\s\u201c\"]))b'(?=[A-Z\s])")
"""A Python ``bytes`` repr that leaked into the text during corpus preparation.

Observed in TICO-19: ``b'Coronaviruses``, ``b'COVID-19``, ``b'Bat SARS``,
``b'Angiotensin`` and ``b' garee`` -- eight records in the built corpus, all
TICO-19, on both the Amharic and the Oromo side.

The pattern is deliberately narrow because Afaan Oromoo writes the hudhaa with
an apostrophe, so a bare ``b'`` cannot be treated as corruption. It must be
preceded by a boundary, a space or an opening quote, and followed by an
uppercase Latin letter or a space. Measured over the corpus's Oromo side, the
common letter-apostrophe bigrams are ``a'`` (36,584), ``y'`` (5,870) and
``i'`` (3,449); ``b'`` appears only in the leaked reprs and in one quoted word
(``nama 'snob' dha``), which this pattern does not match because the ``b`` is
preceded by a letter.
"""

_PII_PHONE = re.compile(r"(?:\+251|\b0)(?:9\d{8}|[1-8]\d{7})\b")
_PII_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Thresholds for every rule, recorded alongside the run that used them.

    :param min_chars: shorter sides than this are too short to be a sentence.
    :param max_chars: longer sides are almost always concatenated text.
    :param max_length_ratio: maximum characters(longer) / characters(shorter).
        Afaan Oromoo text is systematically longer than its Amharic counterpart,
        measured at roughly 1.3 to 1.4 tokens per Amharic token, so this must be
        loose enough not to reject correct pairs. See
        ``docs/methodology/data-quality.md``.
    :param min_lid_confidence: below this, the language verdict is treated as
        unreliable and the record is quarantined rather than excluded.
    :param min_expected_script_fraction: minimum fraction of letters that must be
        in the side's expected script. **Set from measurement, not intuition.**
        An initial 0.80 flagged 167 TICO-19 records that are correct Amharic
        containing untransliterated technical terms and proper nouns ("ACE2",
        "International Baccalaureate Organization"), which is a false-positive
        rate this flag cannot justify. Measured Ethiopic-letter fraction on the
        Amharic side: the AAU corpora sit at 1.000 for the 1st percentile and
        never fall below 0.875, while TICO-19's scientific prose tails to 0.164.
        At 0.50 only 22 TICO-19 records flag, and those are genuinely majority
        Latin. See ``docs/methodology/data-quality.md``.
    """

    min_chars: int = 2
    max_chars: int = 1000
    max_length_ratio: float = 4.0
    min_lid_confidence: float = 0.60
    min_expected_script_fraction: float = 0.50
    check_pii: bool = True

    def describe(self) -> dict[str, float | int | bool]:
        return {
            "min_chars": self.min_chars,
            "max_chars": self.max_chars,
            "max_length_ratio": self.max_length_ratio,
            "min_lid_confidence": self.min_lid_confidence,
            "min_expected_script_fraction": self.min_expected_script_fraction,
            "check_pii": self.check_pii,
        }


EXCLUDING_FLAGS: frozenset[Flag] = frozenset(
    {
        Flag.EMPTY_SIDE,
        Flag.EXACT_DUPLICATE,
        Flag.BENCHMARK_OVERLAP,
        Flag.REVERSE_LEAKAGE,
        Flag.MACHINE_TRANSLATED_SOURCE,
    }
)
"""Flags whose defect is unambiguous, so the record is excluded outright.

Everything else quarantines: the record is set aside for review, not deleted,
because the judgement is a threshold rather than a fact.
"""


def has_markup(text: str) -> bool:
    return bool(_MARKUP.search(text))


def has_url_or_contact(text: str) -> bool:
    return bool(_URL.search(text))


def has_encoding_corruption(text: str) -> bool:
    """Replacement characters, stray control characters, mojibake, or a bytes repr.

    Each of the four is a defect observed in this project's actual sources, not a
    hypothetical one; see the pattern definitions above for the counts.
    """
    if _REPLACEMENT_CHAR in text:
        return True
    if _MOJIBAKE.search(text) or _BYTES_LITERAL.search(text):
        return True
    return any(unicodedata.category(c) == "Cc" and c not in _CONTROL_ALLOWED for c in text)


def digit_sequences(text: str) -> Counter[str]:
    return Counter(_DIGITS.findall(text))


def possible_pii(text: str) -> bool:
    """Ethiopian-format phone numbers or email addresses.

    Deliberately narrow. A broad PII detector on this corpus would flag ordinary
    numerals in public-health text, so the rule targets patterns that are
    specifically contact details.
    """
    return bool(_PII_PHONE.search(text) or _PII_EMAIL.search(text))


def length_ratio(left: str, right: str) -> float:
    shorter, longer = sorted((len(left.strip()), len(right.strip())))
    if shorter == 0:
        return float("inf")
    return longer / shorter


@dataclass(frozen=True, slots=True)
class StageCounts:
    """How many records each rule flagged, and how many reached the next stage."""

    stage: str
    examined: int
    flagged: Mapping[Flag, int] = field(default_factory=dict)

    @property
    def total_flagged(self) -> int:
        return sum(self.flagged.values())

    def describe(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "examined": self.examined,
            "flag_counts": {
                f.value: n
                for f, n in sorted(self.flagged.items(), key=lambda kv: (-kv[1], kv[0].value))
            },
            "records_with_at_least_one_flag": self.total_flagged,
        }


def apply_filters(
    records: Iterable[ParallelRecord],
    *,
    config: FilterConfig | None = None,
    identifier: LanguageIdentifier | None = None,
) -> tuple[list[ParallelRecord], StageCounts]:
    """Flag every record that violates a rule, and count the violations.

    Returns the records, each carrying any flags that fired, and the per-rule
    counts. Record order is preserved. Nothing is removed here; removal is a
    separate, auditable decision made by :func:`partition`.
    """
    cfg = config or FilterConfig()
    counts: Counter[Flag] = Counter()
    out: list[ParallelRecord] = []
    examined = 0

    for record in records:
        examined += 1
        flags = _flags_for(record, cfg, identifier)
        for flag in flags:
            counts[flag] += 1
        out.append(record.with_flags(*flags) if flags else record)

    return out, StageCounts("quality_filters", examined, dict(counts))


def _flags_for(
    record: ParallelRecord,
    cfg: FilterConfig,
    identifier: LanguageIdentifier | None,
) -> list[Flag]:
    flags: list[Flag] = []
    am, om = record.raw_am.strip(), record.raw_om.strip()

    if not am or not om:
        return [Flag.EMPTY_SIDE]

    if len(am) < cfg.min_chars or len(om) < cfg.min_chars:
        flags.append(Flag.TOO_SHORT)
    if len(am) > cfg.max_chars or len(om) > cfg.max_chars:
        flags.append(Flag.TOO_LONG)
    if length_ratio(am, om) > cfg.max_length_ratio:
        flags.append(Flag.LENGTH_RATIO)
    if am == om:
        flags.append(Flag.IDENTICAL_SIDES)
    if has_markup(am) or has_markup(om):
        flags.append(Flag.MARKUP)
    if has_url_or_contact(am) or has_url_or_contact(om):
        flags.append(Flag.URL_OR_BOILERPLATE)
    if has_encoding_corruption(am) or has_encoding_corruption(om):
        flags.append(Flag.ENCODING_CORRUPTION)
    if digit_sequences(am) != digit_sequences(om):
        flags.append(Flag.DIGIT_MISMATCH)
    if cfg.check_pii and (possible_pii(am) or possible_pii(om)):
        flags.append(Flag.POSSIBLE_PII)

    am_profile = script_profile(am)
    om_profile = script_profile(om)
    if am_profile.ethiopic_fraction < cfg.min_expected_script_fraction:
        flags.append(Flag.WRONG_SCRIPT_AM)
    if om_profile.latin_fraction < cfg.min_expected_script_fraction:
        flags.append(Flag.WRONG_SCRIPT_OM)

    flags.extend(_lid_flags(record, cfg, identifier))
    return flags


def _lid_flags(
    record: ParallelRecord,
    cfg: FilterConfig,
    identifier: LanguageIdentifier | None,
) -> list[Flag]:
    """Language-identification flags, using the record's stored verdict if present."""
    am_lid = record.lid_am
    om_lid = record.lid_om
    if identifier is not None:
        am_lid = am_lid or identifier.detect(record.raw_am)
        om_lid = om_lid or identifier.detect(record.raw_om)
    if am_lid is None or om_lid is None:
        return []

    flags: list[Flag] = []
    if am_lid.label != LID_AMHARIC:
        flags.append(Flag.LID_MISMATCH_AM)
    if om_lid.label != LID_OROMO:
        flags.append(Flag.LID_MISMATCH_OM)
    if min(am_lid.confidence, om_lid.confidence) < cfg.min_lid_confidence:
        flags.append(Flag.LID_LOW_CONFIDENCE)
    return flags


def normalize_records(
    records: Iterable[ParallelRecord],
    *,
    amharic: AmharicNormalizer | None = None,
    oromo: OromoNormalizer | None = None,
) -> tuple[list[ParallelRecord], StageCounts, dict[str, int]]:
    """Fill ``norm_am`` and ``norm_om``, leaving raw text untouched.

    Returns the records, stage counts, and the total edits each normalization
    rule made across the corpus. The edit counts are the audit trail: they say
    which rules actually fired on real data, which is how the normalization
    configuration gets justified by evidence rather than by assumption.
    """
    am_normalizer = amharic or AmharicNormalizer()
    om_normalizer = oromo or OromoNormalizer()
    edits: Counter[str] = Counter()
    out: list[ParallelRecord] = []
    examined = 0

    for record in records:
        examined += 1
        am_result = am_normalizer.normalize(record.raw_am)
        om_result = om_normalizer.normalize(record.raw_om)
        for rule, count in am_result.edits_by_rule().items():
            edits[f"am:{rule}"] += count
        for rule, count in om_result.edits_by_rule().items():
            edits[f"om:{rule}"] += count
        out.append(replace(record, norm_am=am_result.text, norm_om=om_result.text))

    return (
        out,
        StageCounts("normalization", examined, {}),
        {
            rule: count
            for rule, count in sorted(edits.items(), key=lambda kv: (-kv[1], kv[0]))
            if count
        },
    )


def identify_languages(
    records: Iterable[ParallelRecord], identifier: LanguageIdentifier
) -> tuple[list[ParallelRecord], StageCounts]:
    """Attach language-identification verdicts to both sides of every record."""
    counts: Counter[Flag] = Counter()
    out: list[ParallelRecord] = []
    examined = 0
    for record in records:
        examined += 1
        out.append(
            replace(
                record,
                lid_am=identifier.detect(record.raw_am),
                lid_om=identifier.detect(record.raw_om),
            )
        )
    return out, StageCounts("language_identification", examined, dict(counts))


@dataclass(frozen=True, slots=True)
class Partition:
    """The result of acting on flags: what is usable, set aside, or dropped."""

    clean: tuple[ParallelRecord, ...]
    quarantined: tuple[ParallelRecord, ...]
    excluded: tuple[ParallelRecord, ...]

    def describe(self) -> dict[str, int]:
        return {
            "clean": len(self.clean),
            "quarantined": len(self.quarantined),
            "excluded": len(self.excluded),
            "total": len(self.clean) + len(self.quarantined) + len(self.excluded),
        }


def partition(records: Sequence[ParallelRecord]) -> Partition:
    """Split flagged records into clean, quarantined and excluded.

    A record is **excluded** only if it carries a flag in :data:`EXCLUDING_FLAGS`,
    whose defects are unambiguous. Any other flag **quarantines** it: it is kept,
    marked, and available for review or for a threshold change. This is the
    mechanism that stops a filtering mistake from destroying data.
    """
    clean: list[ParallelRecord] = []
    quarantined: list[ParallelRecord] = []
    excluded: list[ParallelRecord] = []

    for record in records:
        if not record.flags:
            clean.append(record)
        elif EXCLUDING_FLAGS & set(record.flags):
            excluded.append(replace(record, split=Split.EXCLUDED))
        else:
            quarantined.append(replace(record, split=Split.QUARANTINE))

    return Partition(tuple(clean), tuple(quarantined), tuple(excluded))
