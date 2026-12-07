"""Measure what normalization actually does to this corpus, profile by profile.

A normalization pipeline is a set of claims about which distinctions do not
matter. Each claim is cheap to make and expensive to be wrong about, so this
module measures the consequences on the real corpus instead of reasoning about
them: how the character inventory and vocabulary shrink, how many sentences
change, and above all **which distinct sentences stop being distinct**.

**Collisions are the measurement that matters.** Folding ሐ, ኀ and ሀ together is
defensible because they are pronounced identically in modern Amharic. It is also
many-to-one, so if two different corpus sentences differ only in which of those
characters they use, normalization makes them the same string, and one of them
is silently a duplicate of the other. That is a real event with a count, and
this module reports it per profile rather than leaving it as a risk.

**No folding here is reversible.** The original text is kept, so the *corpus*
loses nothing; the normalized string on its own cannot be unfolded, and nothing
in this project describes it as if it could.

**No stemming, in either language.** Amharic is root-and-pattern and Afaan
Oromoo is agglutinative, so both have obvious-looking affixes to strip and
neither has a validated segmenter here. Stripping them without one would be a
linguistic claim with no evidence behind it, and the brief forbids exactly that.
Morphology is left to the subword tokenizer, which is Round 04's work.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer

Normalize = Callable[[str], str]

ETHIOPIC_BLOCKS = ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF))
"""Ethiopic, Ethiopic Supplement and Ethiopic Extended."""

EXPECTED_PUNCTUATION = frozenset(" .,;:!?'\"()[]{}-–—/%&+*=<>@#$~`|\\\n\t")


def _is_ethiopic(char: str) -> bool:
    point = ord(char)
    return any(low <= point <= high for low, high in ETHIOPIC_BLOCKS)


def _is_expected(char: str, *, script: str) -> bool:
    """Whether a character belongs in text of this script.

    "Unexpected" is not "invalid": a Latin acronym inside Amharic prose is
    expected content. What this finds is the residue a pipeline should look at,
    which in practice is replacement characters, stray control codes and
    characters from scripts nobody meant to include.
    """
    if char.isdigit() or char in EXPECTED_PUNCTUATION:
        return True
    if script == "ethiopic":
        return _is_ethiopic(char) or (char.isascii() and char.isalpha())
    return char.isascii() and char.isalpha()


@dataclass(frozen=True, slots=True)
class Inventory:
    """One side of the corpus, before or after normalization."""

    sentences: int
    characters: int
    distinct_characters: int
    distinct_tokens: int
    unexpected_characters: Mapping[str, int]

    @property
    def unexpected_total(self) -> int:
        return sum(self.unexpected_characters.values())

    def describe(self) -> dict[str, object]:
        return {
            "sentences": self.sentences,
            "characters": self.characters,
            "distinct_characters": self.distinct_characters,
            "distinct_tokens": self.distinct_tokens,
            "unexpected_character_occurrences": self.unexpected_total,
            "unexpected_characters": {
                f"U+{ord(char):04X} {unicodedata.name(char, 'UNNAMED')}": count
                for char, count in sorted(
                    self.unexpected_characters.items(), key=lambda row: -row[1]
                )[:20]
            },
        }


def inventory(sentences: Sequence[str], *, script: str) -> Inventory:
    """Character and vocabulary inventory of one side."""
    characters: Counter[str] = Counter()
    tokens: set[str] = set()
    for sentence in sentences:
        characters.update(sentence)
        tokens.update(sentence.split())
    unexpected = {
        char: count
        for char, count in characters.items()
        if not char.isspace() and not _is_expected(char, script=script)
    }
    return Inventory(
        sentences=len(sentences),
        characters=sum(characters.values()),
        distinct_characters=len(characters),
        distinct_tokens=len(tokens),
        unexpected_characters=unexpected,
    )


@dataclass(frozen=True, slots=True)
class Collision:
    """Distinct raw sentences that normalization turns into one string."""

    normalized: str
    raw_variants: tuple[str, ...]

    @property
    def variants(self) -> int:
        return len(self.raw_variants)

    def describe(self) -> dict[str, object]:
        return {
            "normalized": self.normalized,
            "distinct_raw_variants": self.variants,
            "raw_variants": list(self.raw_variants),
        }


@dataclass(frozen=True, slots=True)
class SideStudy:
    """Everything measured for one language side under one profile."""

    language: str
    profile: str
    before: Inventory
    after: Inventory
    changed_sentences: int
    collisions: tuple[Collision, ...]
    characters_removed: tuple[str, ...]
    characters_introduced: tuple[str, ...]
    top_character_shifts: tuple[tuple[str, int, int], ...]

    @property
    def changed_fraction(self) -> float:
        return self.changed_sentences / self.before.sentences if self.before.sentences else 0.0

    @property
    def colliding_sentences(self) -> int:
        """How many raw sentences lose their distinctness, not how many groups form."""
        return sum(collision.variants for collision in self.collisions)

    @property
    def vocabulary_reduction(self) -> int:
        return self.before.distinct_tokens - self.after.distinct_tokens

    def describe(self) -> dict[str, object]:
        return {
            "language": self.language,
            "profile": self.profile,
            "before": self.before.describe(),
            "after": self.after.describe(),
            "changed_sentences": self.changed_sentences,
            "changed_fraction": round(self.changed_fraction, 4),
            "distinct_character_reduction": (
                self.before.distinct_characters - self.after.distinct_characters
            ),
            "vocabulary_reduction": self.vocabulary_reduction,
            "vocabulary_reduction_fraction": (
                round(self.vocabulary_reduction / self.before.distinct_tokens, 4)
                if self.before.distinct_tokens
                else 0.0
            ),
            "collision_groups": len(self.collisions),
            "colliding_raw_sentences": self.colliding_sentences,
            "characters_removed_from_the_inventory": [
                f"U+{ord(c):04X} {unicodedata.name(c, 'UNNAMED')}" for c in self.characters_removed
            ],
            "characters_introduced": [
                f"U+{ord(c):04X} {unicodedata.name(c, 'UNNAMED')}"
                for c in self.characters_introduced
            ],
            "largest_character_frequency_shifts": [
                {
                    "character": f"U+{ord(char):04X} {unicodedata.name(char, 'UNNAMED')}",
                    "before": before,
                    "after": after,
                }
                for char, before, after in self.top_character_shifts
            ],
            "collision_examples": [c.describe() for c in self.collisions[:5]],
            "reversible": False,
            "reversibility_note": (
                "The folding is many-to-one, so a normalized string cannot be "
                "unfolded. The raw text is preserved on every record, which is what "
                "makes the transformation auditable; it does not make it reversible."
            ),
        }


def study_side(
    language: str,
    profile: str,
    sentences: Sequence[str],
    normalize: Normalize,
    *,
    script: str,
    max_collisions: int = 50,
) -> SideStudy:
    """Measure one profile's effect on one language side.

    Collisions are computed over **distinct** raw sentences. Counting over all
    occurrences would report the corpus's existing repetition as if
    normalization had caused it.
    """
    distinct_raw = list(dict.fromkeys(sentences))
    normalized = [normalize(sentence) for sentence in sentences]
    changed = sum(1 for raw, new in zip(sentences, normalized, strict=True) if raw != new)

    grouped: dict[str, list[str]] = {}
    for raw in distinct_raw:
        grouped.setdefault(normalize(raw), []).append(raw)
    collisions = tuple(
        Collision(normalized=key, raw_variants=tuple(variants))
        for key, variants in grouped.items()
        if len(variants) > 1
    )

    before = inventory(sentences, script=script)
    after = inventory(normalized, script=script)
    before_characters = Counter("".join(sentences))
    after_characters = Counter("".join(normalized))
    removed = tuple(sorted(set(before_characters) - set(after_characters)))
    introduced = tuple(sorted(set(after_characters) - set(before_characters)))
    shifts = sorted(
        (
            (char, before_characters[char], after_characters.get(char, 0))
            for char in set(before_characters) | set(after_characters)
        ),
        key=lambda row: -abs(row[1] - row[2]),
    )[:10]

    return SideStudy(
        language=language,
        profile=profile,
        before=before,
        after=after,
        changed_sentences=changed,
        collisions=tuple(sorted(collisions, key=lambda c: -c.variants)[:max_collisions]),
        characters_removed=removed,
        characters_introduced=introduced,
        top_character_shifts=tuple(shifts),
    )


@dataclass(frozen=True, slots=True)
class PairCollision:
    """Distinct raw pairs that normalization makes identical on both sides.

    The consequence that matters at corpus level: two records that were
    different training examples become the same one, so the deduplication done
    on raw text no longer holds on normalized text.
    """

    normalized_amharic: str
    normalized_oromo: str
    raw_pairs: tuple[tuple[str, str], ...]

    def describe(self) -> dict[str, object]:
        return {
            "normalized_amharic": self.normalized_amharic,
            "normalized_oromo": self.normalized_oromo,
            "distinct_raw_pairs": len(self.raw_pairs),
            "raw_pairs": [{"amharic": am, "oromo": om} for am, om in self.raw_pairs],
        }


def pair_collisions(
    pairs: Sequence[tuple[str, str]],
    normalize_amharic: Normalize,
    normalize_oromo: Normalize,
    *,
    limit: int = 50,
) -> list[PairCollision]:
    """Distinct raw pairs that collapse to one normalized pair."""
    grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for amharic, oromo in dict.fromkeys(pairs):
        key = (normalize_amharic(amharic), normalize_oromo(oromo))
        grouped.setdefault(key, []).append((amharic, oromo))
    collisions = [
        PairCollision(normalized_amharic=key[0], normalized_oromo=key[1], raw_pairs=tuple(group))
        for key, group in grouped.items()
        if len(group) > 1
    ]
    return sorted(collisions, key=lambda c: -len(c.raw_pairs))[:limit]


@dataclass(frozen=True, slots=True)
class Profile:
    """A named normalization setting, with what it claims and what it costs."""

    name: str
    amharic: AmharicNormalizer
    oromo: OromoNormalizer
    claim: str
    lossy_steps: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "claim": self.claim,
            "amharic_rules": [rule.name for rule in self.amharic.rules],
            "oromo_rules": [rule.name for rule in self.oromo.rules],
            "lossy_steps": list(self.lossy_steps),
        }


def profiles() -> tuple[Profile, ...]:
    """The three profiles, ordered from fewest claims to most.

    ``default`` is what Round 02 built the corpus with and is listed between the
    other two so that the comparison reads as a cost curve rather than as a
    defence of the existing choice.
    """
    return (
        Profile(
            name="conservative",
            amharic=AmharicNormalizer(
                fold_homophones=False, fold_velar_h=False, wordspace_to_space=False
            ),
            oromo=OromoNormalizer(lowercase=False),
            claim=(
                "Only encoding differences are meaningless: composition form, "
                "zero-width and bidi controls, quote and dash variants, and in Afaan "
                "Oromoo the apostrophe variants that all write the hudhaa. No letter "
                "is folded onto another."
            ),
            lossy_steps=(),
        ),
        Profile(
            name="default",
            amharic=AmharicNormalizer(),
            oromo=OromoNormalizer(),
            claim=(
                "Additionally, the four Fidel homophone families are the same letter "
                "for this purpose, and the word separator ፡ is a space. Pronounced "
                "identically in modern Amharic, written interchangeably across "
                "sources, and the folding is many-to-one and not reversible."
            ),
            lossy_steps=("fold_homophones", "wordspace_to_space"),
        ),
        Profile(
            name="expanded",
            amharic=AmharicNormalizer(fold_velar_h=True),
            oromo=OromoNormalizer(lowercase=True),
            claim=(
                "Additionally, the ኸ series folds onto ሀ and Afaan Oromoo case "
                "carries nothing. Both are contested. The velar-h fold is a dialectal "
                "merger rather than a universal one, and lowercasing discards the "
                "proper-noun information the cased NLLB-200 checkpoints can use, so "
                "this profile exists to be measured, not to be adopted by default."
            ),
            lossy_steps=("fold_homophones", "wordspace_to_space", "fold_velar_h", "lowercase"),
        ),
    )
