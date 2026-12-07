"""The registry of corpus sources, as data rather than prose.

Every field here was read from the source itself or from its paper. Where a value
is unknown it is ``None`` or the string ``"unknown"``, never a guess. Where a
source carries no licence, ``license_id`` is ``"none"``, which is a finding and
not a permission.

``redistributable`` governs whether a file may leave this machine. It is ``False``
for every source unless the licence positively allows redistribution, because the
repository is public and no corpus is ever committed to it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum


class Availability(StrEnum):
    """Whether we can actually obtain the source."""

    PUBLIC = "public"
    GATED = "gated"
    BLOCKED = "blocked"
    NOT_RELEASED = "not_released"


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One downloadable artefact belonging to a source."""

    url: str
    relative_path: str
    language: str | None = None
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class Source:
    """A corpus source and everything needed to acquire and cite it.

    :param dataset_id: our stable identifier, used as ``ParallelRecord.dataset``.
    :param title: human-readable name.
    :param canonical_url: the authoritative landing page or repository.
    :param version: upstream version or revision, or ``"unknown"``.
    :param license_id: SPDX identifier where one applies, ``"CC0-1.0"``,
        ``"none"`` for no licence at all, or a named non-SPDX licence.
    :param license_note: the usage restriction in the owner's own words.
    :param redistributable: may we republish the data? Defaults to ``False``.
    :param reported_pairs: the pair count claimed by the source or its paper.
        **A claim, not a measurement.** Measured counts live in the manifest.
    :param domain: text domain.
    :param alignment_method: how the parallel pairs were produced.
    :param official_splits: upstream split names we must preserve, if any.
    :param availability: whether acquisition is possible.
    :param blocker: why acquisition fails, when it does.
    :param files: artefacts to download. Empty when acquisition is blocked.
    """

    dataset_id: str
    title: str
    canonical_url: str
    version: str
    license_id: str
    license_note: str
    domain: str
    alignment_method: str
    availability: Availability
    redistributable: bool = False
    reported_pairs: int | None = None
    official_splits: tuple[str, ...] = ()
    blocker: str | None = None
    files: tuple[SourceFile, ...] = ()
    citation: str | None = None

    def __post_init__(self) -> None:
        if self.availability is Availability.PUBLIC and not self.files:
            raise ValueError(f"{self.dataset_id}: marked public but lists no files to download")
        if self.availability is not Availability.PUBLIC and not self.blocker:
            raise ValueError(f"{self.dataset_id}: not public, so it must state a blocker")


_AAU_RAW = (
    "https://raw.githubusercontent.com/AAUThematic4LT/"
    "Parallel-Corpora-for-Ethiopian-Languages/master/"
    "Exp%20III%20Local%20to%20Local/Spritual"
)

AAU_JW = Source(
    dataset_id="aau_jw_bible",
    title="AAU Parallel Corpora, JW Bible, Amharic-Afaan Oromoo",
    canonical_url=("https://github.com/AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages"),
    version="master@2019-12-11",
    license_id="none",
    license_note=(
        "No LICENSE file. README: 'Whoever is using them for research and "
        "educational purposes, should cite the papers.' A conditional permission "
        "for research use, not a licence. No redistribution permission."
    ),
    redistributable=False,
    reported_pairs=11457,
    domain="religious",
    alignment_method="unknown_sentence_aligned",
    availability=Availability.PUBLIC,
    citation="teferra-abate-etal-2018-parallel",
    files=(
        SourceFile(f"{_AAU_RAW}/jw_bible/amh_oro/amh_oa.txt", "amh_oa.txt", "amh_Ethi"),
        SourceFile(f"{_AAU_RAW}/jw_bible/amh_oro/oro_oa.txt", "oro_oa.txt", "gaz_Latn"),
    ),
)

AAU_JW_DAILY = Source(
    dataset_id="aau_jw_daily",
    title="AAU Parallel Corpora, JW daily texts, Amharic-Afaan Oromoo",
    canonical_url=("https://github.com/AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages"),
    version="master@2019-12-11",
    license_id="none",
    license_note=(
        "No LICENSE file. README requests citation for research and educational "
        "use. No redistribution permission."
    ),
    redistributable=False,
    reported_pairs=None,
    domain="religious",
    alignment_method="unknown_sentence_aligned",
    availability=Availability.PUBLIC,
    citation="teferra-abate-etal-2018-parallel",
    files=(
        SourceFile(f"{_AAU_RAW}/jw_daily/amh_oro/amh_oa.txt", "amh_oa.txt", "amh_Ethi"),
        SourceFile(f"{_AAU_RAW}/jw_daily/amh_oro/oro_oa.txt", "oro_oa.txt", "gaz_Latn"),
    ),
)

TICO19 = Source(
    dataset_id="tico19",
    title="TICO-19, Translation Initiative for COvid-19",
    canonical_url="https://tico-19.github.io/",
    version="2020-10-28",
    license_id="CC0-1.0",
    license_note=(
        "'All content is made publicly available through a Creative Commons CC0 "
        "license' (tico-19.github.io). Public domain dedication; redistribution "
        "is permitted."
    ),
    redistributable=True,
    reported_pairs=3071,
    domain="public_health",
    alignment_method="human_translation",
    availability=Availability.PUBLIC,
    official_splits=("dev", "test"),
    files=(
        SourceFile(
            "https://tico-19.github.io/data/tico19-testset.zip",
            "tico19-testset.zip",
        ),
    ),
)

FLORES200 = Source(
    dataset_id="flores200",
    title="FLORES-200 evaluation benchmark",
    canonical_url="https://github.com/facebookresearch/flores",
    version="flores200",
    license_id="CC-BY-SA-4.0",
    license_note=(
        "CC-BY-SA-4.0 per the official README. The hidden test split's "
        "references are withheld by the maintainers and are not available to us."
    ),
    redistributable=True,
    reported_pairs=3001,
    domain="wikipedia",
    alignment_method="professional_translation",
    availability=Availability.PUBLIC,
    official_splits=("dev", "devtest"),
    files=(
        SourceFile(
            "https://tinyurl.com/flores200dataset",
            "flores200_dataset.tar.gz",
        ),
    ),
)

YESWA_STORIES = Source(
    dataset_id="yeswa_stories",
    title="Yeswa-Stories, three-way parallel dataset of female African figures",
    canonical_url="https://huggingface.co/datasets/bethelhemyemane/yeswa-stories",
    version="unknown",
    license_id="NOODL",
    license_note=(
        "Nwulite Obodo Open Data License, "
        "https://licensingafricandatasets.com/nwulite-obodo-license. Not a "
        "Creative Commons licence. Whether it permits machine-translation "
        "training use has NOT been determined and must be read before any such "
        "use. The paper itself is CC-BY-ND, which is a separate instrument."
    ),
    redistributable=False,
    reported_pairs=1300,
    domain="narrative_biographical",
    alignment_method="human_translation",
    availability=Availability.BLOCKED,
    blocker=(
        "The Hugging Face dataset endpoint returns 'does not exist, or is not "
        "accessible without authentication (private or gated)'. Requires "
        "authentication and possibly author approval. Separately, the NOODL "
        "licence must be interpreted before use. Owner decision required."
    ),
    citation="mamo-nigatu-2026-yeswa",
)

ETHIOMT = Source(
    dataset_id="ethiomt",
    title="EthioMT parallel corpus for low-resource Ethiopian languages",
    canonical_url="https://arxiv.org/abs/2403.19365",
    version="unknown",
    license_id="unknown",
    license_note="No licence stated; no release located.",
    redistributable=False,
    reported_pairs=None,
    domain="mixed",
    alignment_method="not_applicable",
    availability=Availability.NOT_RELEASED,
    blocker=(
        "Contains NO direct Amharic-Afaan Oromoo subset: the paper's own "
        "contribution statement is 'a new parallel corpus for 15 Ethiopian "
        "languages paired with English'. Every pair is X-English. The paper "
        "states no public release URL. Not a source for this project."
    ),
)

JEREMAION_MT = Source(
    dataset_id="jeremaion_mt",
    title="jeremaion Amharic-Afaan Oromo parallel text dataset",
    canonical_url=("https://github.com/jeremaion/amharic-afan-oromo-parallel-text-dataset"),
    version="main@2023-10-05",
    license_id="none",
    license_note="No LICENSE file.",
    redistributable=False,
    reported_pairs=None,
    domain="mixed_tatoeba_style",
    alignment_method="machine_translation_double_pivot",
    availability=Availability.PUBLIC,
    files=(
        SourceFile(
            "https://raw.githubusercontent.com/jeremaion/"
            "amharic-afan-oromo-parallel-text-dataset/main/amh_omo.txt",
            "amh_omo.txt",
        ),
    ),
)

REGISTRY: Mapping[str, Source] = {
    source.dataset_id: source
    for source in (
        AAU_JW,
        AAU_JW_DAILY,
        TICO19,
        FLORES200,
        YESWA_STORIES,
        ETHIOMT,
        JEREMAION_MT,
    )
}

TRAINING_EXCLUDED: Mapping[str, str] = {
    "flores200": (
        "Evaluation benchmark and NLLB-200's own test set. Never used for "
        "training, validation, or tokenizer fitting."
    ),
    "jeremaion_mt": (
        "Google Translate output double-pivoted through English. Training on it "
        "would distil an external translation service through an English pivot, "
        "contradicting the project's premise. Retained as an adversarial fixture "
        "only."
    ),
}


def acquirable() -> Sequence[Source]:
    """Sources we can actually download, in registry order."""
    return [s for s in REGISTRY.values() if s.availability is Availability.PUBLIC]


def blocked() -> Sequence[Source]:
    """Sources that are registered but cannot be acquired, with their blockers."""
    return [s for s in REGISTRY.values() if s.availability is not Availability.PUBLIC]
