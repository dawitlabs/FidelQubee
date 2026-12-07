"""Tokenizer requirements for Amharic and Afaan Oromoo, written as checks.

A requirements document that cannot fail is a wish list. Every requirement in
``docs/architecture/tokenizer-architecture.md`` is therefore a
:class:`Requirement` here, carrying probe text and a predicate over a candidate
tokenizer, so a tokenizer can be held against the list and the list can be
wrong in public.

**The distinction this module exists to protect.** A tokenizer that splits
``manatti`` into ``mana`` + ``tti`` has not found a morpheme boundary; it has
found a frequent substring boundary that happens to coincide with one. The two
are recorded under different names throughout:
:attr:`Evidence.OBSERVED` for what a tokenizer measurably does, and
:attr:`Evidence.NATIVE_SPEAKER_REQUIRED` for anything whose correctness only a
bilingual speaker can settle. No requirement in this module upgrades itself from
the second to the first by passing.

**What a failing requirement means.** Mostly a cost, not a defect. NLLB-200
splits Amharic words into 2.19 pieces on average; that is a sequence-length
cost, and nothing here says a tokenizer must achieve some fertility. The
requirements that are genuinely pass-or-fail are the preservation ones: a
tokenizer that cannot round-trip Afaan Oromoo vowel length, or that loses an
Ethiopic character, is unusable for this project at any fertility.

**Every check runs through token ids, never through the piece strings.** This is
not a style preference; it was a defect here first. ``MBart50Tokenizer`` turns
``ⶉ`` into the pieces ``['▁', 'ⶉ']``, and ``convert_tokens_to_string`` rebuilds
the character from them, so a string-path check reports it preserved. The id
path returns ``[6, 3]``, and 3 is ``<unk>``: the encoder receives an unknown
token and the character is gone. The first version of ``AM-01`` below passed
mBART-50 for exactly that reason. The ids are what the model sees, so the ids
are what is checked, and ``XX-06`` exists to catch the disagreement itself.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from fidelqubee.normalization.oromo import QUBEE_DIGRAPHS, letter_doubling_profile
from fidelqubee.tokenization.evaluation import Candidate

ETHIOPIC_BLOCKS: tuple[tuple[int, int, str], ...] = (
    (0x1200, 0x137F, "Ethiopic"),
    (0x1380, 0x139F, "Ethiopic Supplement"),
    (0x2D80, 0x2DDF, "Ethiopic Extended"),
    (0xAB00, 0xAB2F, "Ethiopic Extended-A"),
    (0x1E7E0, 0x1E7FF, "Ethiopic Extended-B"),
)
"""The five Unicode blocks that carry Fidel.

Amharic itself needs only the first. The others hold syllables used by Tigrinya,
Ge'ez liturgical text, Sebatbeit and other Ethiosemitic and Omotic languages,
and they matter here because Round 03 found three of them in the corpus
(U+2D89, U+2D90) among mBART-50's four unknown tokens. A tokenizer covering only
U+1200..U+137F is adequate for Amharic prose and will drop characters that
actually occur in acquired text.
"""


class Evidence(StrEnum):
    """What kind of claim a requirement's verdict is."""

    OBSERVED = "observed"
    """Measured from the tokenizer's own behaviour. Reproducible, and silent
    about linguistic correctness."""

    NATIVE_SPEAKER_REQUIRED = "native_speaker_required"
    """Cannot be settled by measurement. Recorded with a verdict of ``None`` and
    carried into ``docs/methodology/human-evaluation.md`` as an open question."""


class Severity(StrEnum):
    """What a failure costs."""

    BLOCKING = "blocking"
    """The tokenizer is unusable for this project. Information is destroyed."""

    COST = "cost"
    """The tokenizer works and something is more expensive than it could be."""

    DIAGNOSTIC = "diagnostic"
    """Recorded to characterize behaviour; no pass or fail is implied."""


ProbeCheck = Callable[["Candidate", str], bool]
"""A predicate over a tokenizer and one probe sentence.

Takes the whole :class:`fidelqubee.tokenization.evaluation.Candidate` rather
than a tokenize function, so every check can reach the id path. The module
docstring has the defect that made this necessary.
"""


@dataclass(frozen=True, slots=True)
class Requirement:
    """One requirement, its probe text, and how to decide it.

    :param check: ``None`` for a :attr:`Evidence.NATIVE_SPEAKER_REQUIRED`
        requirement. A requirement nobody can mechanically decide must not carry
        a predicate that pretends otherwise.
    """

    requirement_id: str
    language: str
    title: str
    rationale: str
    probes: tuple[str, ...]
    evidence: Evidence
    severity: Severity
    check: ProbeCheck | None = None

    def evaluate(self, candidate: Candidate) -> RequirementResult:
        if self.check is None:
            return RequirementResult(requirement=self, verdict=None, failures=())
        failures = tuple(probe for probe in self.probes if not self.check(candidate, probe))
        return RequirementResult(requirement=self, verdict=not failures, failures=failures)


@dataclass(frozen=True, slots=True)
class RequirementResult:
    """A requirement held against one tokenizer.

    :param verdict: ``None`` where no measurement can decide it. Not ``False``:
        an unanswerable question is not a failure, and conflating them would let
        a tokenizer look worse than the evidence supports.
    """

    requirement: Requirement
    verdict: bool | None
    failures: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            "requirement_id": self.requirement.requirement_id,
            "language": self.requirement.language,
            "title": self.requirement.title,
            "evidence": self.requirement.evidence.value,
            "severity": self.requirement.severity.value,
            "verdict": self.verdict,
            "probes": len(self.requirement.probes),
            "failing_probes": list(self.failures),
            "rationale": self.requirement.rationale,
        }


def _decoded(candidate: Candidate, probe: str) -> str:
    """What the model would receive, decoded back.

    ``candidate.decode(candidate.ids(probe))``, never the piece strings. An
    unrepresentable character arrives here as ``<unk>`` rather than as itself,
    which is the whole point.
    """
    return candidate.decode(candidate.ids(probe))


def _no_character_lost(candidate: Candidate, probe: str) -> bool:
    """Every non-space character survives the id round trip.

    Weaker than a round trip on purpose: SentencePiece normalizes whitespace, so
    a tokenizer can be faithful to the letters and still fail string equality.
    This separates the two failures instead of reporting one.
    """
    before = [c for c in probe if not c.isspace()]
    after = [c for c in _decoded(candidate, probe) if not c.isspace()]
    return before == after


def _doubling_preserved(candidate: Candidate, probe: str) -> bool:
    """Vowel length and gemination survive the id round trip.

    Reuses :func:`fidelqubee.normalization.oromo.letter_doubling_profile`, the
    same measurement the corpus pipeline's normalizer is gated on, so the
    tokenizer is held to the rule the rest of the project already enforces.
    """
    return letter_doubling_profile(probe) == letter_doubling_profile(_decoded(candidate, probe))


def _pieces_agree_with_ids(candidate: Candidate, probe: str) -> bool:
    """The piece list and the id list agree about what is unknown.

    mBART-50 fails this. Any coverage figure taken from the piece strings
    therefore overstates what the model sees, which is a reporting defect
    rather than a modelling one and worth its own name.
    """
    unknown_ids = sum(1 for i in candidate.ids(probe) if i == candidate.unknown_id)
    unknown_pieces = sum(1 for p in candidate.pieces(probe) if p in {"<unk>", "⁇"})
    return unknown_ids == unknown_pieces


def _digraph_not_separated(candidate: Candidate, probe: str) -> bool:
    """A Qubee digraph is not split across two pieces.

    ``dh``, ``ny``, ``ph``, ``sh`` and ``ch`` each write a single consonant that
    has no single-letter spelling. A tokenizer that emits ``d`` + ``h`` has not
    lost information, because detokenization restores the string; it has made the
    model learn that two symbols sometimes mean one sound. Recorded as a cost.
    """
    pieces = [p.lstrip("▁") for p in candidate.pieces(probe)]
    rebuilt = "".join(pieces)
    for digraph in QUBEE_DIGRAPHS:
        start = 0
        while (index := rebuilt.find(digraph, start)) != -1:
            if _splits_at(pieces, index + 1):
                return False
            start = index + 1
    return True


def _splits_at(pieces: Sequence[str], offset: int) -> bool:
    cursor = 0
    for piece in pieces[:-1]:
        cursor += len(piece)
        if cursor == offset:
            return True
    return False


def _single_piece(candidate: Candidate, probe: str) -> bool:
    return len(candidate.ids(probe)) == 1


def _no_unknown(candidate: Candidate, probe: str) -> bool:
    return not any(i == candidate.unknown_id for i in candidate.ids(probe))


def _ethiopic_characters(text: str) -> list[str]:
    return [c for c in text if any(lo <= ord(c) <= hi for lo, hi, _ in ETHIOPIC_BLOCKS)]


def _ethiopic_preserved(candidate: Candidate, probe: str) -> bool:
    return _ethiopic_characters(probe) == _ethiopic_characters(_decoded(candidate, probe))


AMHARIC_REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        requirement_id="AM-01",
        language="amh_Ethi",
        title="Every Ethiopic character in the corpus survives tokenization",
        rationale=(
            "Fidel is a syllabary: one character carries a consonant and a vowel, "
            "so a dropped character drops a syllable rather than a diacritic. "
            "Round 03 measured 4 unknown tokens from mBART-50 and 72 from "
            "NLLB-200 over the same text, so this is not hypothetical."
        ),
        probes=(
            "ሰላም ነህ",
            "ኢትዮጵያ",
            "ጤና ይስጥልኝ",
            "ⶉ ጱ ⶐ",
        ),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_ethiopic_preserved,
    ),
    Requirement(
        requirement_id="AM-02",
        language="amh_Ethi",
        title="Homophone letters are not silently folded by the tokenizer",
        rationale=(
            "The four Fidel homophone families (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) are "
            "pronounced alike and written interchangeably. Folding them is a "
            "defensible corpus decision and this project makes it explicitly, in "
            "an auditable normalization profile. A tokenizer that folds them "
            "internally makes the same decision invisibly, and then the profile "
            "comparison in Phase G measures nothing."
        ),
        probes=("ሐሰብ", "ሰላም", "ዐለም", "ፀሐይ"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="AM-03",
        language="amh_Ethi",
        title="The Ethiopic word separator and full stop are not dropped",
        rationale=(
            "U+1361 (፡) separates words in older typography and U+1362 (።) ends "
            "a sentence. Dropping either changes the token stream the model sees "
            "at exactly the boundaries it needs to learn."
        ),
        probes=("ቃል፡ሁለት", "ይህ ነው።", "አንድ፣ ሁለት፤ ሶስት።"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="AM-04",
        language="amh_Ethi",
        title="Ethiopic and Arabic numerals both survive, distinguishably",
        rationale=(
            "Ethiopic numerals (፩፪፫) and Arabic digits both occur in the corpus, "
            "and digit mismatch between the two sides is the single largest "
            "rejection reason in the whole pipeline. A tokenizer that maps "
            "either into the other would make that check meaningless."
        ),
        probes=("፩፪፫", "123", "በ2026 ዓ.ም."),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="AM-05",
        language="amh_Ethi",
        title="Mixed Ethiopic and Latin text in one sentence survives",
        rationale=(
            "Public-health text in the corpus carries Latin acronyms and product "
            "names inside Amharic sentences. A tokenizer whose character coverage "
            "was fitted on one script drops the other."
        ),
        probes=("COVID-19 ክትባት", "WHO እንዳለው", "ሀ b ሐ c"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="AM-06",
        language="amh_Ethi",
        title="Common prefixes and suffixes are not split from their stem at random",
        rationale=(
            "Amharic marks definiteness, possession, case and negation with "
            "bound affixes: ቤት (house), ቤቱ (the house), ቤታችን (our house), "
            "አልሄደም (he did not go) wraps negation around the verb with አል- and "
            "-ም. Whether a tokenizer's boundaries land on those affixes is "
            "measurable; whether its segmentation is morphologically right is not."
        ),
        probes=("ቤት", "ቤቱ", "ቤታችን", "አልሄደም"),
        evidence=Evidence.NATIVE_SPEAKER_REQUIRED,
        severity=Severity.DIAGNOSTIC,
        check=None,
    ),
    Requirement(
        requirement_id="AM-07",
        language="amh_Ethi",
        title="Root-and-pattern morphology is not recoverable from subwords",
        rationale=(
            "Amharic verbs are built by interleaving a consonantal root with a "
            "vowel pattern, so ሰበረ, ይሰብራል and ተሰበረ share a root that is not a "
            "contiguous substring of any of them. No substring-based tokenizer "
            "can represent that relationship, and this requirement exists to "
            "record the limitation rather than to be passed."
        ),
        probes=("ሰበረ", "ይሰብራል", "ተሰበረ"),
        evidence=Evidence.NATIVE_SPEAKER_REQUIRED,
        severity=Severity.DIAGNOSTIC,
        check=None,
    ),
)

OROMO_REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        requirement_id="OM-01",
        language="gaz_Latn",
        title="Vowel length survives tokenization and detokenization",
        rationale=(
            "Vowel length is phonemic in Afaan Oromoo: lafa is earth and laafaa "
            "is soft. This is the project's hardest constraint and the one "
            "OromoNormalizer is gated on at runtime, so the tokenizer is held to "
            "the same rule rather than trusted with it."
        ),
        probes=("lafa laafaa", "bade baade", "jira jiraa", "hin dhufne"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_doubling_preserved,
    ),
    Requirement(
        requirement_id="OM-02",
        language="gaz_Latn",
        title="Consonant gemination survives tokenization and detokenization",
        rationale=(
            "Gemination is phonemic too: badaa is bad and baddaa is highland. A "
            "tokenizer that collapses a doubled consonant merges two words."
        ),
        probes=("badaa baddaa", "mana manni", "qotte qottee", "obboleessa"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_doubling_preserved,
    ),
    Requirement(
        requirement_id="OM-03",
        language="gaz_Latn",
        title="The hudhaa is preserved as written, in every apostrophe variant",
        rationale=(
            "The apostrophe writes a glottal stop, a consonant, not punctuation. "
            "ja'a (six) and jaa (love) differ by it. The first version of this "
            "requirement probed only U+0027 and passed NLLB-200, which was the "
            "wrong question: the raw corpus writes the hudhaa as U+2019 RIGHT "
            "SINGLE QUOTATION MARK 1,115 times, and NLLB-200 has no piece for "
            "U+2019, so it drops the consonant from every one of those words. "
            "The probes now carry the variants the corpus actually contains, "
            "which is what makes this requirement the argument for the "
            "normalization pipeline rather than a formality."
        ),
        probes=(
            "ja'a",
            "ba'e",
            "dhaga'e",
            "hin ta'u",
            "qal\u2019aan",
            "ce\u2019eeraa",
            "dhaga\u2019amaa",
            "ba\u2019aa",
        ),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="OM-04",
        language="gaz_Latn",
        title="Qubee digraphs are not split across piece boundaries",
        rationale=(
            "ch, dh, ny, ph and sh each write one consonant with no single-letter "
            "spelling. Splitting dh into d and h costs nothing in information and "
            "makes the model learn the digraph convention from data instead of "
            "receiving it. A cost, not a defect."
        ),
        probes=("dhufe", "nyaata", "phaawulos", "shan", "chaappaa"),
        evidence=Evidence.OBSERVED,
        severity=Severity.COST,
        check=_digraph_not_separated,
    ),
    Requirement(
        requirement_id="OM-05",
        language="gaz_Latn",
        title="Case is preserved unless a normalization profile removed it",
        rationale=(
            "Afaan Oromoo uses case for proper nouns and sentence starts, and the "
            "pretrained NLLB-200 vocabulary is cased, so lowercasing inside the "
            "tokenizer would discard information the checkpoint can use. The "
            "expanded normalization profile lowercases deliberately and is "
            "measured against the others in Phase G."
        ),
        probes=("Finfinnee", "Oromiyaa", "Waaqayyo", "Akkam jirta"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="OM-06",
        language="gaz_Latn",
        title="Long agglutinated words tokenize without unknown pieces",
        rationale=(
            "Afaan Oromoo stacks inflectional suffixes onto one surface word, so "
            "the corpus contains words longer than any vocabulary will hold "
            "whole. Fragmentation is expected and acceptable; an unknown piece is "
            "not, because it means the word cannot be represented at all."
        ),
        probes=(
            "mannichatti",
            "barsiisaawwaniif",
            "hojjattootaaf",
            "walitti-dhufeenyaan",
        ),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_unknown,
    ),
    Requirement(
        requirement_id="OM-07",
        language="gaz_Latn",
        title="Inflectional suffix boundaries are not morpheme boundaries",
        rationale=(
            "mana / manaa / manatti / manicha inflect one lexeme for case and "
            "definiteness. A tokenizer may split manatti as mana + tti and that "
            "looks like morphology; it is a frequent-substring boundary that "
            "coincides with one, and the reference BPE implementation in "
            "fidelqubee.tokenization.algorithms splits the same word as "
            "man|a|t|t|i, through the geminate, on four words of training text. "
            "Only a bilingual speaker can judge the segmentation."
        ),
        probes=("mana", "manaa", "manatti", "manicha", "mannichatti"),
        evidence=Evidence.NATIVE_SPEAKER_REQUIRED,
        severity=Severity.DIAGNOSTIC,
        check=None,
    ),
    Requirement(
        requirement_id="OM-08",
        language="gaz_Latn",
        title="Dialect and orthographic variation is unmeasured, not absent",
        rationale=(
            "gaz_Latn names West Central Oromo, one member of the Oromo "
            "macrolanguage. Round 03's language identification carries the same "
            "limitation: no evaluation sentence in this project has a dialect "
            "label, so no tokenizer measurement here can be read as covering "
            "Borana, Arsi or Harar varieties."
        ),
        probes=("jira", "jiraa", "dhufe", "dhufte"),
        evidence=Evidence.NATIVE_SPEAKER_REQUIRED,
        severity=Severity.DIAGNOSTIC,
        check=None,
    ),
)

SHARED_REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        requirement_id="XX-01",
        language="both",
        title="Empty and whitespace-only input is handled without error",
        rationale=(
            "A blank line reaches the tokenizer from any real pipeline. It must "
            "produce no pieces rather than an exception or a spurious token."
        ),
        probes=("", " ", "\t", "\n"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_character_lost,
    ),
    Requirement(
        requirement_id="XX-02",
        language="both",
        title="Unicode normalization form is settled before tokenization",
        rationale=(
            "Ethiopic has no canonical decompositions, so NFC is a no-op for "
            "Amharic; Latin does, so a composed and a decomposed Qubee vowel are "
            "different byte strings for the same word. The corpus pipeline "
            "applies NFC and SentencePiece applies its own normalizer, and Phase "
            "G exists to stop the two from being applied twice."
        ),
        probes=("laafaa", unicodedata.normalize("NFD", "laafaa"), "ሰላም"),
        evidence=Evidence.OBSERVED,
        severity=Severity.DIAGNOSTIC,
        check=None,
    ),
    Requirement(
        requirement_id="XX-03",
        language="both",
        title="A sentence mixing both project languages tokenizes without unknowns",
        rationale=(
            "Bilingual sentences occur in acquired web text and will occur in the "
            "Round 10 application's input box, where a user may paste either "
            "language or both. A single tokenizer must cover both scripts."
        ),
        probes=("ሰላም Akkam jirta", "mana ቤት", "Oromiyaa ኦሮሚያ"),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_unknown,
    ),
    Requirement(
        requirement_id="XX-04",
        language="both",
        title="A word far longer than any vocabulary entry still encodes",
        rationale=(
            "Concatenated or corrupted input produces words of hundreds of "
            "characters. Byte fallback or character fallback must catch them; the "
            "failure mode without it is an unknown token that silently erases the "
            "whole word."
        ),
        probes=("mana" * 60, "ሰላም" * 60, "a" * 400),
        evidence=Evidence.OBSERVED,
        severity=Severity.BLOCKING,
        check=_no_unknown,
    ),
    Requirement(
        requirement_id="XX-06",
        language="both",
        title="The piece list agrees with the id list about unknown tokens",
        rationale=(
            "mBART-50 fails this. tokenize('ⶉ') returns ['▁', 'ⶉ'] and "
            "convert_tokens_to_string rebuilds the character, while the encoder "
            "receives [6, 3] where 3 is <unk>. Any coverage figure taken from the "
            "piece strings overstates what the model sees, and this project's own "
            "AM-01 check passed mBART-50 for that reason until every check was "
            "moved onto the id path."
        ),
        probes=("ⶉ", "ጱ", "ⶐ", "ሰላም", "mana"),
        evidence=Evidence.OBSERVED,
        severity=Severity.DIAGNOSTIC,
        check=_pieces_agree_with_ids,
    ),
    Requirement(
        requirement_id="XX-05",
        language="both",
        title="A single character encodes to a single piece where it is in vocabulary",
        rationale=(
            "The floor of the coverage question. A tokenizer that needs two "
            "pieces for one Fidel syllable is paying twice for the commonest "
            "unit of the script."
        ),
        probes=("ሰ", "a", "'"),
        evidence=Evidence.OBSERVED,
        severity=Severity.COST,
        check=_single_piece,
    ),
)

ALL_REQUIREMENTS: tuple[Requirement, ...] = (
    *AMHARIC_REQUIREMENTS,
    *OROMO_REQUIREMENTS,
    *SHARED_REQUIREMENTS,
)


def evaluate_all(
    candidate: Candidate,
    requirements: Sequence[Requirement] = ALL_REQUIREMENTS,
) -> tuple[RequirementResult, ...]:
    """Hold one tokenizer against every requirement."""
    return tuple(r.evaluate(candidate) for r in requirements)


def summarize(results: Sequence[RequirementResult]) -> dict[str, object]:
    """Counts by verdict and severity, plus the blocking failures by name."""
    blocking = [
        r.requirement.requirement_id
        for r in results
        if r.verdict is False and r.requirement.severity is Severity.BLOCKING
    ]
    costs = [
        r.requirement.requirement_id
        for r in results
        if r.verdict is False and r.requirement.severity is Severity.COST
    ]
    return {
        "requirements": len(results),
        "passed": sum(1 for r in results if r.verdict is True),
        "failed": sum(1 for r in results if r.verdict is False),
        "undecidable_by_measurement": sum(1 for r in results if r.verdict is None),
        "blocking_failures": blocking,
        "cost_failures": costs,
        "usable": not blocking,
        "results": [r.describe() for r in results],
    }
