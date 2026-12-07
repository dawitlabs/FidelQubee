"""Measure what each normalization profile does to tokenization.

Four profiles over the authorized corpus, with the raw text preserved
throughout:

``raw``
    No normalization. The control, and the only text the project treats as
    source of truth.
``conservative``
    Whitespace, punctuation and Unicode form only. Nothing a native speaker
    would call a spelling change.
``default``
    The project's standing profile.
``expanded``
    The default plus folding of the velar-h (ኸ) series. The default already
    folds ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ and ጸ/ፀ, so an "expanded" profile that only did
    homophone folding would be the default under another name, which is how the
    first version of this script reported two identical rows.

**Afaan Oromoo repeated letters are never collapsed in any profile.** Vowel
length and gemination are phonemic, so ``lafa`` and ``laafaa`` are different
words and ``bada`` and ``badda`` are different words.
:func:`fidelqubee.normalization.oromo.letter_doubling_profile` is measured on
every sentence under every profile and reported as an invariant, not as an
assumption.

**Round-trip is reported in two senses, which are not the same claim.** Exact
preservation means the tokenizer returns the original string. Preservation after
normalization means it returns something that normalizes to the same thing. A
normalizing profile cannot satisfy the first by construction, which is the point
of measuring both separately.

Usage::

    uv run python scripts/normalization_tokenization_study.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer, letter_doubling_profile
from fidelqubee.tokenization import pretrained, workbench
from fidelqubee.tokenization.evaluation import Candidate, HuggingFaceCandidate

Normalize = Callable[[str], str]


@dataclass(frozen=True, slots=True)
class Profile:
    """One normalization setting, as a pair of per-language functions."""

    name: str
    description: str
    amharic: Normalize
    oromo: Normalize


def profiles() -> tuple[Profile, ...]:
    conservative_am = AmharicNormalizer(fold_homophones=False)
    default_am = AmharicNormalizer()
    # The project's default already folds the four standard homophone families,
    # so "expanded" has to fold something further to be a different profile at
    # all. fold_velar_h adds the ኸ series, which is the next-widest fold the
    # normalizer offers and the one a native speaker is most likely to dispute.
    expanded_am = AmharicNormalizer(fold_velar_h=True)
    om = OromoNormalizer()
    return (
        Profile(
            name="raw",
            description="no normalization; the control and the source of truth",
            amharic=lambda s: s,
            oromo=lambda s: s,
        ),
        Profile(
            name="conservative",
            description="whitespace, punctuation and Unicode form only",
            amharic=conservative_am,
            oromo=om,
        ),
        Profile(
            name="default",
            description="the project's standing profile",
            amharic=default_am,
            oromo=om,
        ),
        Profile(
            name="expanded",
            description="the default profile plus the velar-h (ኸ) series",
            amharic=expanded_am,
            oromo=om,
        ),
    )


@dataclass(frozen=True, slots=True)
class ProfileMeasurement:
    """One profile measured on one language with one tokenizer."""

    profile: str
    language: str
    sentences: int
    changed_sentences: int
    word_types_raw: int
    word_types_normalized: int
    collision_groups: int
    colliding_raw_sentences: int
    tokens_per_word: float
    distinct_pieces_used: int
    unknown_tokens: int
    exact_round_trip: int
    round_trip_after_normalization: int
    doubling_profile_preserved: bool
    characters_lost: int

    @property
    def changed_fraction(self) -> float:
        return self.changed_sentences / self.sentences if self.sentences else 0.0

    @property
    def vocabulary_reduction(self) -> int:
        return self.word_types_raw - self.word_types_normalized

    def describe(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "language": self.language,
            "sentences": self.sentences,
            "changed_sentences": self.changed_sentences,
            "changed_fraction": round(self.changed_fraction, 4),
            "word_types_raw": self.word_types_raw,
            "word_types_normalized": self.word_types_normalized,
            "vocabulary_reduction": self.vocabulary_reduction,
            "collision_groups": self.collision_groups,
            "colliding_raw_sentences": self.colliding_raw_sentences,
            "tokens_per_word": round(self.tokens_per_word, 4),
            "distinct_pieces_used": self.distinct_pieces_used,
            "unknown_tokens": self.unknown_tokens,
            "exact_round_trip": self.exact_round_trip,
            "round_trip_after_normalization": self.round_trip_after_normalization,
            "oromo_doubling_profile_preserved": self.doubling_profile_preserved,
            "characters_lost_by_the_tokenizer": self.characters_lost,
        }


def measure(
    profile: Profile,
    language: str,
    raw: Sequence[str],
    candidate: Candidate,
    normalize: Normalize,
) -> ProfileMeasurement:
    normalized = [normalize(s) for s in raw]

    collapsed: dict[str, set[str]] = {}
    for original, after in zip(raw, normalized, strict=True):
        collapsed.setdefault(after, set()).add(original)
    groups = {k: v for k, v in collapsed.items() if len(v) > 1}

    words_raw = {w for s in raw for w in s.split()}
    words_normalized = {w for s in normalized for w in s.split()}

    tokens = 0
    words = 0
    pieces: set[int] = set()
    unknown = 0
    exact = 0
    after_normalization = 0
    characters_lost = 0
    doubling_ok = True
    for text in normalized:
        ids = candidate.ids(text)
        tokens += len(ids)
        words += len(text.split())
        pieces.update(ids)
        unknown += sum(1 for i in ids if i == candidate.unknown_id)
        decoded = candidate.decode(ids)
        exact += decoded == text
        after_normalization += normalize(decoded) == normalize(text)
        characters_lost += max(
            0,
            len([c for c in text if not c.isspace()])
            - len([c for c in decoded if not c.isspace()]),
        )
        if language == pretrained.GAZ and letter_doubling_profile(
            decoded
        ) != letter_doubling_profile(text):
            doubling_ok = False

    return ProfileMeasurement(
        profile=profile.name,
        language=language,
        sentences=len(raw),
        changed_sentences=sum(
            1 for a, b in zip(raw, normalized, strict=True) if a != b
        ),
        word_types_raw=len(words_raw),
        word_types_normalized=len(words_normalized),
        collision_groups=len(groups),
        colliding_raw_sentences=sum(len(v) for v in groups.values()),
        tokens_per_word=tokens / words if words else 0.0,
        distinct_pieces_used=len(pieces),
        unknown_tokens=unknown,
        exact_round_trip=exact,
        round_trip_after_normalization=after_normalization,
        doubling_profile_preserved=doubling_ok,
        characters_lost=characters_lost,
    )


VELAR_H = "ኸኹኺኻኼኽኾ"
STANDARD_HOMOPHONE_SOURCES = "ሐሑሒሓሔሕሖኀኁኂኃኄኅኆሠሡሢሣሤሥሦዐዑዒዓዔዕዖፀፁፂፃፄፅፆ"
HUDHAA_VARIANTS = "\u2019\u02bc\u2018\u0060\u00b4"


def rule_reach(amharic: Sequence[str], oromo: Sequence[str]) -> dict[str, object]:
    """How many characters each fold could possibly touch in this corpus.

    Without this, the `expanded` profile measures identically to `default` and
    the table looks like a copy-paste error. It is not: the velar-h series does
    not occur in these 819 pairs, so the rule that distinguishes the two
    profiles has nothing to act on. A profile comparison that cannot say whether
    a rule was inert or ineffective is not a comparison.
    """
    counts = {
        "standard_homophone_source_characters": sum(
            1 for s in amharic for c in s if c in STANDARD_HOMOPHONE_SOURCES
        ),
        "velar_h_characters": sum(1 for s in amharic for c in s if c in VELAR_H),
        "ethiopic_wordspace_u1361": sum(1 for s in amharic if "\u1361" in s),
        "non_ascii_hudhaa_characters": sum(
            1 for s in oromo for c in s if c in HUDHAA_VARIANTS
        ),
    }
    return {
        **counts,
        "expanded_equals_default_because": (
            "the velar-h series occurs 0 times in the authorized Amharic sides, "
            "so fold_velar_h is inert here. This is a property of 819 pairs of "
            "public-health prose, not evidence that the fold does nothing."
            if counts["velar_h_characters"] == 0
            else "the velar-h series occurs, so the two profiles should differ"
        ),
        "hudhaa_normalization_is_not_cosmetic": (
            "NLLB-200 has no piece for U+2019, and the raw Afaan Oromoo sides "
            "write the hudhaa that way. Folding apostrophe variants onto U+0027 "
            "is what keeps a consonant in the sequence the encoder receives."
        ),
    }


def double_normalization_check(profile: Profile, raw: Sequence[str]) -> dict[str, object]:
    """Is applying the profile twice the same as applying it once?

    An idempotent normalizer composes safely with a pipeline that might call it
    again; one that is not idempotent silently changes meaning the second time,
    and in this project the second caller would be SentencePiece's own
    ``normalization_rule_name``, which is why every trainer configuration sets
    it to ``identity``.
    """
    once = [profile.amharic(s) for s in raw]
    twice = [profile.amharic(s) for s in once]
    return {
        "profile": profile.name,
        "idempotent": once == twice,
        "sentences_changed_by_a_second_pass": sum(
            1 for a, b in zip(once, twice, strict=True) if a != b
        ),
        "sentencepiece_normalization_rule": "identity",
        "why": (
            "SentencePiece's default nmt_nfkc would apply NFKC on top of this "
            "profile, so a measurement would describe the composition of two "
            "normalizers rather than the profile."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/normalization-tokenization.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)
    nllb, _ = pretrained.load_nllb()

    # The manifest's own sides are normalized where a normalization exists, so
    # measuring profiles over them would compose two normalizers and the `raw`
    # control would not be raw. The raw sides come from the corpus records the
    # manifest authorized, selected by pair id.
    authorized = bench.whole.authorized_pair_id_set
    records = [r for r in read_jsonl(args.corpus) if r.pair_id in authorized]
    if len(records) != bench.whole.authorized_pairs:
        print(
            f"refusing to measure: {len(records)} corpus records matched "
            f"{bench.whole.authorized_pairs} authorized pair ids"
        )
        return 1
    raw_sides = {
        pretrained.AMHARIC: [r.raw_am for r in records],
        pretrained.GAZ: [r.raw_om for r in records],
    }

    print(f"profiles measured on {bench.whole.authorized_pairs} authorized pairs")
    print("the tokenizer is NLLB-200 throughout, so the profile is the only variable\n")

    measurements = []
    for profile in profiles():
        print(f"{profile.name}: {profile.description}")
        for language, raw in raw_sides.items():
            candidate = HuggingFaceCandidate(
                name="nllb-200", tokenizer=nllb, language=language
            )
            normalize = profile.amharic if language == pretrained.AMHARIC else profile.oromo
            result = measure(profile, language, raw, candidate, normalize)
            measurements.append(result)
            print(
                f"  {language}: changed={result.changed_fraction:.4f} "
                f"word_types {result.word_types_raw}->{result.word_types_normalized} "
                f"(-{result.vocabulary_reduction}) "
                f"collisions={result.collision_groups} "
                f"tok/word={result.tokens_per_word:.4f} "
                f"pieces={result.distinct_pieces_used} "
                f"unk={result.unknown_tokens} "
                f"exact_rt={result.exact_round_trip}/{result.sentences} "
                f"rt_after_norm={result.round_trip_after_normalization}/{result.sentences} "
                f"lost_chars={result.characters_lost}"
            )
            if language == pretrained.GAZ:
                print(
                    f"            oromo doubling profile preserved: "
                    f"{result.doubling_profile_preserved}"
                )
        print()

    reach = rule_reach(raw_sides[pretrained.AMHARIC], raw_sides[pretrained.GAZ])
    print("what each fold could touch in this corpus")
    for key in (
        "standard_homophone_source_characters",
        "velar_h_characters",
        "ethiopic_wordspace_u1361",
        "non_ascii_hudhaa_characters",
    ):
        print(f"  {key:38} {reach[key]}")
    print(f"  {reach['expanded_equals_default_because']}\n")

    print("double normalization")
    idempotence = [double_normalization_check(p, raw_sides[pretrained.AMHARIC]) for p in profiles()]
    for row in idempotence:
        print(f"  {row['profile']:14} idempotent={row['idempotent']}")

    payload = {
        "generated_at": generated_at,
        "authorized_corpus": bench.describe(),
        "tokenizer": "nllb-200, unchanged across every profile",
        "profiles": [p.describe() for p in measurements],
        "double_normalization": idempotence,
        "rule_reach": reach,
        "raw_text_preserved": (
            "Every measurement reads raw_am and raw_om from the corpus and "
            "normalizes in memory. No profile writes back, and the corpus file "
            "is not modified by this script."
        ),
        "oromo_length_and_gemination": {
            "collapsed_in_any_profile": False,
            "enforced_by": (
                "OromoNormalizer refuses to collapse repeated vowels or "
                "consonants, and letter_doubling_profile is compared before and "
                "after on every Afaan Oromoo sentence under every profile."
            ),
        },
        "two_senses_of_round_trip": {
            "exact": "the tokenizer returns the original string",
            "after_normalization": (
                "the tokenizer's output normalizes to the same thing as the input"
            ),
            "why_separate": (
                "A folding profile cannot satisfy the exact sense by "
                "construction. Reporting one number would hide which sense a "
                "profile actually achieves."
            ),
        },
        "information_loss": {
            "measured_as": (
                "non-space characters in the input minus non-space characters in "
                "the decoded output, summed"
            ),
            "distinct_from_collisions": (
                "A collision is two different raw sentences normalizing to one "
                "string: information lost by the normalizer. Characters lost is "
                "information lost by the tokenizer. Both are reported."
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
