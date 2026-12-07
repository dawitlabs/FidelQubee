"""The measured rights registry. Every quote was read from the stated URL.

Retrieval date for every entry in this module is **2026-12-07**. Commands that
reproduced the quotes are listed in ``docs/rounds/ROUND_03_EVIDENCE.md``.

The entries are ordered by how much of the corpus they govern, so the largest
restriction appears first.
"""

from __future__ import annotations

from collections.abc import Mapping

from fidelqubee.governance.licensing import (
    AGGREGATOR_ROLE,
    LicenceEvidence,
    Permission,
    RightsRecord,
    SourceRights,
    UsageRight,
)

RETRIEVED = "2026-12-07"

_PERMITTED_ALL: Mapping[UsageRight, Permission] = {
    UsageRight.ACADEMIC_RESEARCH: Permission.PERMITTED,
    UsageRight.MODEL_TRAINING: Permission.PERMITTED,
    UsageRight.COMMERCIAL_USE: Permission.PERMITTED,
    UsageRight.DATASET_REDISTRIBUTION: Permission.PERMITTED,
    UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.PERMITTED,
    UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.PERMITTED,
    UsageRight.ATTRIBUTION_REQUIRED: Permission.PERMITTED,
}

WATCH_TOWER = RightsRecord(
    party="Watch Tower Bible and Tract Society of Pennsylvania",
    role="rights_holder",
    licence_label="jw.org Terms of Use (proprietary, all rights reserved)",
    permissions={
        # "for your own personal and non-commercial purposes" is a grant to an
        # individual reader, not to a research programme, and it is narrower than
        # academic research use. Recorded as unknown rather than permitted.
        UsageRight.ACADEMIC_RESEARCH: Permission.UNKNOWN,
        # The terms address reading, copying and distributing the publications.
        # They do not address fitting their text into a tokenizer vocabulary or
        # into model weights, so nobody has answered the question.
        UsageRight.MODEL_TRAINING: Permission.UNKNOWN,
        UsageRight.COMMERCIAL_USE: Permission.PROHIBITED,
        UsageRight.DATASET_REDISTRIBUTION: Permission.PROHIBITED,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.PROHIBITED,
        # Whether publishing model weights trained on this text constitutes
        # distributing the text is a legal question this project cannot answer.
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.UNKNOWN,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
    },
    evidence=(
        LicenceEvidence(
            quote=(
                "Unless otherwise indicated, all text and other information on this "
                "website are the intellectual property of Watch Tower Bible and Tract "
                "Society of Pennsylvania"
            ),
            url="https://www.jw.org/en/terms-of-use/",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "you may: View, download, and print Watch Tower's copyrighted artwork, "
                "electronic publications, music, photos, text, or videos from this "
                "website for your own personal and non-commercial purposes."
            ),
            url="https://www.jw.org/en/terms-of-use/",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "You may not: Post artwork, electronic publications, trademarks, "
                "music, photos, videos, or articles from this website on the Internet "
                "(any website, file-sharing site, video-sharing site, or social "
                "network)."
            ),
            url="https://www.jw.org/en/terms-of-use/",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "Distribute artwork, electronic publications, trademarks, music, "
                "photos, text, or videos from this website with or as part of any "
                "software application (including uploading such materials to a server "
                "for use by a software application)."
            ),
            url="https://www.jw.org/en/terms-of-use/",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "Reproduce, duplicate, copy, distribute, or otherwise exploit any "
                "artwork, electronic publications, trademarks, music, photos, text, or "
                "videos on this website for a commercial purpose or for money (even if "
                "no profit is involved)."
            ),
            url="https://www.jw.org/en/terms-of-use/",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "The source text of both AAU Jehovah's Witnesses corpora. These terms "
        "govern jw.org; whether they reach a third party's 2018 research corpus "
        "derived from the same publications is undetermined, and is the reason "
        "every right above is prohibited or unknown rather than permitted."
    ),
)

AAU_REDISTRIBUTOR = RightsRecord(
    party="Addis Ababa University (AAUThematic4LT repository)",
    role="redistributor",
    licence_label="no licence stated; README requests citation for research and educational use",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.CONDITIONAL,
        # "research and educational purposes" reaches training a research model,
        # over text the AAU owns. It owns none of this text, so the resolved
        # answer comes from the rights holder above rather than from here.
        UsageRight.MODEL_TRAINING: Permission.CONDITIONAL,
        UsageRight.COMMERCIAL_USE: Permission.UNKNOWN,
        UsageRight.DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.UNKNOWN,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
    },
    evidence=(
        LicenceEvidence(
            quote=(
                "Whoever is using them for research and educational purposes, should "
                "cite the papers."
            ),
            url=(
                "https://raw.githubusercontent.com/AAUThematic4LT/"
                "Parallel-Corpora-for-Ethiopian-Languages/master/README.md"
            ),
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote='"license": null',
            url=(
                "https://api.github.com/repos/AAUThematic4LT/"
                "Parallel-Corpora-for-Ethiopian-Languages"
            ),
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "A conditional permission from the corpus compiler, who is not the rights "
        "holder of the underlying publications and therefore cannot grant "
        "permissions over them. The repository carries no LICENSE file; the "
        "GitHub API reports its licence as null."
    ),
)

TICO19_HOLDER = RightsRecord(
    party="TICO-19 project (Facebook AI, Google, Translators without Borders et al.)",
    role="rights_holder",
    licence_label="CC0-1.0",
    permissions=_PERMITTED_ALL,
    evidence=(
        LicenceEvidence(
            quote="All content is made publicly available through a Creative Commons CC0 license.",
            url="https://tico-19.github.io/",
            retrieved=RETRIEVED,
        ),
    ),
    note="A public-domain dedication. The only source in this corpus with every right granted.",
)

FLORES_HOLDER = RightsRecord(
    party="Meta AI (FLORES-200)",
    role="rights_holder",
    licence_label="CC-BY-SA-4.0",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.PERMITTED,
        # The licence permits it. This project's own reservation policy forbids
        # it, and a policy is not a permission: fidelqubee.audit.benchmarks
        # holds the gate that keeps reserved rows out of every fitted artifact.
        UsageRight.MODEL_TRAINING: Permission.PERMITTED,
        UsageRight.COMMERCIAL_USE: Permission.PERMITTED,
        UsageRight.DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.PERMITTED,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
    },
    evidence=(
        LicenceEvidence(
            quote="* FLORES-200: CC-BY-SA 4.0",
            url="https://raw.githubusercontent.com/facebookresearch/flores/main/README.md",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "Share-alike: redistribution of the benchmark or a derived dataset "
        "requires the same licence and attribution. Used only as a reserved "
        "evaluation set and never redistributed by this project."
    ),
)

WIKIMEDIA_HOLDER = RightsRecord(
    party="Wikimedia contributors",
    role="rights_holder",
    licence_label="CC-BY-SA-4.0 (and GFDL)",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.PERMITTED,
        UsageRight.MODEL_TRAINING: Permission.PERMITTED,
        UsageRight.COMMERCIAL_USE: Permission.PERMITTED,
        UsageRight.DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.PERMITTED,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
    },
    evidence=(
        LicenceEvidence(
            quote=(
                "Creative Commons Attribution-ShareAlike 4.0 International License "
                '("CC BY-SA 4.0"), and GNU Free Documentation License ("GFDL")'
            ),
            url="https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "License: <a href=https://creativecommons.org/licenses/by-sa/4.0/>CC-BY-SA 4.0</a>"
            ),
            url="README inside OPUS-wikimedia/v20260327/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "Wikipedia translations published by the wikimedia foundation and "
                "their article translation system. The parallel data sets are "
                "published at https://dumps.wikimedia.org/other/contenttranslation "
                "NEW: additional sentence alignment to avoid long segments in "
                "translation units"
            ),
            url="README inside OPUS-wikimedia/v20260327/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "Text contributed to Wikimedia projects, including translations produced "
        "with the Content Translation tool, which is what the OPUS wikimedia "
        "corpus is built from. Attribution and share-alike attach to any "
        "redistribution."
    ),
)

OPUS_AGGREGATOR = RightsRecord(
    party="OPUS (University of Helsinki)",
    role=AGGREGATOR_ROLE,
    licence_label="aggregator; redistributes each corpus under its own terms",
    permissions={},
    evidence=(
        LicenceEvidence(
            quote=(
                '{"corpus": "wikimedia", "version": "v20260327", "alignment_pairs": '
                '748, "url": "https://object.pouta.csc.fi/OPUS-wikimedia/v20260327/'
                'moses/am-om.txt.zip"}'
            ),
            url="https://opus.nlpl.eu/opusapi/?source=am&target=om&version=latest",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "OPUS packaging adds no rights of its own, so this record grants and "
        "withholds nothing and is skipped when the stack is intersected. It "
        "stays in the stack as provenance: it is how the corpus was located and "
        "how its pair counts were measured. Availability through OPUS is never "
        "the basis of a permission here."
    ),
)

WEB_CRAWL_UNDERLYING = RightsRecord(
    party="unidentified web publishers (CommonCrawl-derived bitext)",
    role="rights_holder",
    licence_label="unknown; per-page copyright retained by each publisher",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.UNKNOWN,
        UsageRight.MODEL_TRAINING: Permission.UNKNOWN,
        UsageRight.COMMERCIAL_USE: Permission.UNKNOWN,
        UsageRight.DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.UNKNOWN,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.UNKNOWN,
    },
    evidence=(
        LicenceEvidence(
            quote=(
                "We do not own any of the text from which the data has been "
                "extracted. We only offer files that we believe we are free to "
                "redistribute."
            ),
            url="LICENSE inside OPUS-XLEnt/v1.2/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "No claims of intellectual property are made on the work of "
                "preparation of the corpus."
            ),
            url="README inside OPUS-MultiCCAligned/v1.1/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote=(
                "this license only governs the rights over the Database, and not "
                "the contents of the Database individually"
            ),
            url="LICENSE (ODC-By 1.0) inside OPUS-NLLB/v1/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "Bitext mined from web crawl carries the copyright of each page it came "
        "from, and the mining process does not record which page that was in a "
        "form that could be checked. The distributors say so themselves: XLEnt "
        "disclaims ownership of the extracted text, MultiCCAligned claims no "
        "intellectual property in the corpus, and the ODC-By licence shipped with "
        "OPUS-NLLB governs the database only and explicitly not its contents. A "
        "database licence is therefore not a content licence, and no right can be "
        "established per sentence, which is why every crawl-derived source here "
        "is quarantined rather than used."
    ),
)

ODC_BY_DATABASE = RightsRecord(
    party="AllenAI / OPUS (NLLB bitext database)",
    role="redistributor",
    licence_label="ODC-By 1.0 (database rights only)",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.PERMITTED,
        UsageRight.MODEL_TRAINING: Permission.PERMITTED,
        UsageRight.COMMERCIAL_USE: Permission.PERMITTED,
        UsageRight.DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.PERMITTED,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
    },
    evidence=(
        LicenceEvidence(
            quote="License: <a href=https://opendatacommons.org/licenses/by/1-0/>ODC-By</a>",
            url="README inside OPUS-NLLB/v1/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "A genuine licence, and a narrow one. It covers the database and, by its "
        "own preamble, not the contents. Recording it separately from the content "
        "layer is the whole point: the permissive label here is true and does not "
        "reach the sentences."
    ),
)

UBUNTU_TRANSLATIONS = RightsRecord(
    party="Ubuntu translators (Launchpad)",
    role="rights_holder",
    licence_label="unknown; the project's translation licensing page could not be read",
    permissions={},
    evidence=(
        LicenceEvidence(
            quote=(
                "The data set comes with the same license as the original sources. "
                "Please, check the information about the source that is given on "
                "http://opus.nlpl.eu/Ubuntu-v14.10.php"
            ),
            url="LICENSE inside OPUS-Ubuntu/v14.10/moses/am-om.txt.zip",
            retrieved=RETRIEVED,
        ),
        LicenceEvidence(
            quote="HTTP 404",
            url="https://wiki.ubuntu.com/UbuntuTranslations/Licensing",
            retrieved=RETRIEVED,
        ),
    ),
    note=(
        "The distributor defers to the original sources, and the page that would "
        "state how Launchpad translations are licensed returned 404 on the "
        "retrieval date. The chain therefore terminates without a licence. "
        "Recorded as unknown rather than guessed from the surrounding project's "
        "code licence, which does not govern translations."
    ),
)

MACHINE_TRANSLATION_SERVICE = RightsRecord(
    party="external machine-translation service (per the dataset's own README)",
    role="rights_holder",
    licence_label="unknown; service terms typically restrict derived model training",
    permissions={
        UsageRight.ACADEMIC_RESEARCH: Permission.UNKNOWN,
        # The dataset's README names no service, so no terms could be read. The
        # widely-reported restriction on training from service output is not
        # recorded as a prohibition here because it was not retrieved for this
        # service; the methodological exclusion is what actually binds.
        UsageRight.MODEL_TRAINING: Permission.UNKNOWN,
        UsageRight.COMMERCIAL_USE: Permission.PROHIBITED,
        UsageRight.DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.UNKNOWN,
        UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.UNKNOWN,
        UsageRight.ATTRIBUTION_REQUIRED: Permission.UNKNOWN,
    },
    note=(
        "Output of a commercial translation service. Excluded on methodological "
        "grounds first, in Round 02: training on it would distil another system "
        "rather than adapt a model. The rights position is a second, independent "
        "reason not to use it."
    ),
)


def _rights(
    dataset_id: str, *stack: RightsRecord, quarantine: str = "", notes: tuple[str, ...] = ()
) -> SourceRights:
    return SourceRights(
        dataset_id=dataset_id,
        stack=stack,
        quarantine_reason=quarantine,
        extra_notes=notes,
    )


REGISTRY: Mapping[str, SourceRights] = {
    "aau_jw_bible": _rights(
        "aau_jw_bible",
        AAU_REDISTRIBUTOR,
        WATCH_TOWER,
        notes=(
            "7,834 accepted pairs: 55% of the corpus and 64% of the training split.",
            "Redistribution is prohibited by the underlying terms, so the files "
            "stay out of Git and off any server.",
        ),
    ),
    "aau_jw_daily": _rights(
        "aau_jw_daily",
        AAU_REDISTRIBUTOR,
        WATCH_TOWER,
        notes=("3,417 accepted pairs: 24% of the corpus and 28% of the training split.",),
    ),
    "tico19": _rights(
        "tico19",
        TICO19_HOLDER,
        notes=("2,985 accepted pairs: 21% of the corpus and 7.5% of the training split.",),
    ),
    "flores200": _rights(
        "flores200",
        FLORES_HOLDER,
        notes=("2,009 reserved benchmark pairs. Never used for training or tokenizer fitting.",),
    ),
    "opus_wikimedia": _rights(
        "opus_wikimedia",
        OPUS_AGGREGATOR,
        WIKIMEDIA_HOLDER,
        notes=(
            "748 pairs reported by the OPUS API for am-om, version v20260327; "
            "748 lines measured on both sides after acquisition.",
            "Human-translated encyclopedic text: the only non-religious, "
            "non-public-health human-translated candidate found this round.",
        ),
    ),
    "opus_nllb": _rights(
        "opus_nllb",
        OPUS_AGGREGATOR,
        ODC_BY_DATABASE,
        WEB_CRAWL_UNDERLYING,
        quarantine=(
            "Mined from web crawl. Per-sentence copyright cannot be established, "
            "and Round 01 found non-Afaan-Oromoo targets among its highest-scoring "
            "rows. Acquired and held as a quarantined, labelled mined set."
        ),
        notes=(
            "109,805 pairs reported by the OPUS API for am-om, version v1; "
            "109,805 lines measured on both sides after acquisition.",
            "The ODC-By licence is real and permissive over the database. It is "
            "the content layer, not the licence, that blocks use.",
        ),
    ),
    "opus_multiccaligned": _rights(
        "opus_multiccaligned",
        OPUS_AGGREGATOR,
        WEB_CRAWL_UNDERLYING,
        quarantine="Mined from web crawl; per-sentence copyright cannot be established.",
        notes=(
            "907 pairs reported by the OPUS API for am-om, version v1.1; 907 lines "
            "measured on both sides after acquisition.",
            "Pivoted via English at mining time, per the corpus README.",
        ),
    ),
    "opus_xlent": _rights(
        "opus_xlent",
        OPUS_AGGREGATOR,
        WEB_CRAWL_UNDERLYING,
        quarantine=(
            "Mined from web crawl, and the units are named-entity pairs rather "
            "than sentences, so it is not sentence-level parallel data."
        ),
        notes=(
            "385 pairs reported by the OPUS API for am-om, version v1.2; 385 lines "
            "measured on both sides after acquisition.",
            "Inspection of the first rows shows English on the Afaan Oromoo side "
            "(for example 'Ethiopia', 'Toyota'), so the pairs are not even "
            "reliably bilingual.",
        ),
    ),
    "opus_ubuntu": _rights(
        "opus_ubuntu",
        OPUS_AGGREGATOR,
        UBUNTU_TRANSLATIONS,
        quarantine=(
            "Ubuntu translation licensing could not be read: "
            "https://wiki.ubuntu.com/UbuntuTranslations/Licensing returned HTTP 404 "
            "on 2026-12-07. Permissions unknown, so the data is quarantined."
        ),
        notes=(
            "OPUS reports no alignment-pair count for am-om, version v14.10. "
            "161 lines measured on both sides after acquisition: software "
            "interface strings, not prose, and several rows are identical on both "
            "sides (for example 'locale noexpr').",
        ),
    ),
    "jeremaion_mt": _rights(
        "jeremaion_mt",
        MACHINE_TRANSLATION_SERVICE,
        quarantine=(
            "Machine-translated, double-pivoted through English by the dataset's "
            "own account. Excluded from training in Round 02 and retained only as "
            "an adversarial fixture."
        ),
        notes=("208,906 records, all excluded.",),
    ),
    "yeswa_stories": _rights(
        "yeswa_stories",
        RightsRecord(
            party="Yeswa-Stories authors",
            role="rights_holder",
            licence_label="Nwulite Obodo Open Data License (NOODL)",
            permissions={
                UsageRight.ACADEMIC_RESEARCH: Permission.UNKNOWN,
                UsageRight.MODEL_TRAINING: Permission.UNKNOWN,
                UsageRight.COMMERCIAL_USE: Permission.UNKNOWN,
                UsageRight.DATASET_REDISTRIBUTION: Permission.UNKNOWN,
                UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.UNKNOWN,
                UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.UNKNOWN,
                UsageRight.ATTRIBUTION_REQUIRED: Permission.UNKNOWN,
            },
            evidence=(
                LicenceEvidence(
                    quote='{"error":"Invalid username or password."}',
                    url="https://huggingface.co/api/datasets/bethelhemyemane/yeswa-stories",
                    retrieved=RETRIEVED,
                ),
            ),
            note=(
                "NOODL is not a Creative Commons instrument and its terms have not "
                "been read. The dataset endpoint still refuses anonymous access, so "
                "neither the data nor its licence file could be retrieved."
            ),
        ),
        quarantine="Access blocked and licence unread. Owner decision required.",
        notes=("1,300 pairs claimed by the paper. Nothing acquired.",),
    ),
    "ethiomt": _rights(
        "ethiomt",
        RightsRecord(
            party="EthioMT authors",
            role="rights_holder",
            licence_label="no licence stated; no public release located",
            permissions={},
            note=(
                "Resolved in Round 02 as containing no direct Amharic-Afaan Oromoo "
                "subset: every pair is X-English."
            ),
        ),
        quarantine="Not released, and contains no direct am-om subset.",
    ),
}

MODEL_RIGHTS: Mapping[str, RightsRecord] = {
    "nllb-200-distilled-600M": RightsRecord(
        party="Meta AI",
        role="rights_holder",
        licence_label="CC-BY-NC-4.0",
        permissions={
            UsageRight.ACADEMIC_RESEARCH: Permission.PERMITTED,
            # Adaptation is permitted; the noncommercial condition rides into
            # every derivative, which is why this is conditional and not granted.
            UsageRight.MODEL_TRAINING: Permission.CONDITIONAL,
            UsageRight.COMMERCIAL_USE: Permission.PROHIBITED,
            UsageRight.DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
            UsageRight.DERIVED_DATASET_REDISTRIBUTION: Permission.CONDITIONAL,
            UsageRight.MODEL_WEIGHT_PUBLICATION: Permission.CONDITIONAL,
            UsageRight.ATTRIBUTION_REQUIRED: Permission.CONDITIONAL,
        },
        evidence=(
            LicenceEvidence(
                quote='"license": "cc-by-nc-4.0"',
                url="https://huggingface.co/api/models/facebook/nllb-200-distilled-600M",
                retrieved=RETRIEVED,
            ),
        ),
        note=(
            "Noncommercial. A fine-tuned derivative inherits the condition, which "
            "scopes the Round 10 application to a noncommercial academic "
            "demonstration. The same licence applies to the 1.3B checkpoint."
        ),
    ),
    "mbart-large-50": RightsRecord(
        party="Meta AI",
        role="rights_holder",
        licence_label="MIT",
        permissions=_PERMITTED_ALL,
        evidence=(
            LicenceEvidence(
                quote='"license": "mit"',
                url="https://huggingface.co/api/models/facebook/mbart-large-50",
                retrieved=RETRIEVED,
            ),
        ),
        note=(
            "Permissive. The licence is not what blocks mBART-50; its missing "
            "language tokens are, and Phase J measures what that costs."
        ),
    ),
}
