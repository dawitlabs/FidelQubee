"""Re-measure Round 04's reported values instead of reading them back.

Round 04 was classified CONDITIONAL PASS against a list of reported figures.
This script recomputes as many of them as can be recomputed from the repository
in under a minute, and reads the artifact only where recomputation would mean
repeating an expensive fit.

**The distinction matters, so it is recorded per check.** A value carrying
``method=recomputed`` was derived here from the corpus, the pinned tokenizer
files or arithmetic, and the artifact was not consulted. A value carrying
``method=artifact`` was read from ``artifacts/round04`` and checked for internal
consistency only; it reproduces the artifact, not the measurement. Reporting the
two as one number is how a verification pass comes to certify its own inputs.

**Run-dependent values are compared under a tolerance and labelled.** Timings
and peak resident memory are properties of this machine under its load, not of
the code. Round 04 reported them as point values; several do not reproduce as
point values, and the drift is the finding rather than an error to be
reconciled. Those checks carry ``run_dependent=true``, never fail the run, and
are reported with both figures so a reader can see the spread.

**Four claims were corrected rather than reproduced**; see :data:`CORRECTIONS`.
Each lived only in prose, and the checks below assert the corrected values, so
reverting a document fails this script instead of passing quietly.

Exits non-zero if any reproducible value is contradicted.

Usage::

    uv run python scripts/research/verify_round04.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import sentencepiece as spm
from transformers import NllbTokenizer, PreTrainedTokenizerBase

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.governance import licensing, training_manifest
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.normalization.oromo import HUDHAA, OromoNormalizer
from fidelqubee.tokenization.evaluation import embedding_cost
from fidelqubee.tokenization.pretrained import (
    AMHARIC,
    EXPECTED_NLLB_LENGTH,
    GAZ,
    NLLB_DIR,
    PUBLISHED_LANGUAGE_IDS,
    REQUIRED_NLLB_FILES,
    IncompleteArtifactSetError,
    conditioned,
    load_nllb,
    reconstruct_without_tokenizer_json,
    token_id,
    verify_language_ids,
)

NAIVE_NLLB_LENGTH = 256_002
"""What ``NllbTokenizer.from_pretrained`` reports with no repair applied.

Round 04's first finding, reproduced here rather than cited: a defect that is
only quoted stops being checked the moment the library changes."""

SOFT_LIMIT_VOCABULARY = 5_779
"""The vocabulary both soft-limit Unigram requests converge on.

A property of the 653-pair fitting text, which is why the 8,000 and the 16,000
request produce the same vocabulary."""

TIMING_TOLERANCE = 0.50
"""How far a run-dependent figure may drift and still be called consistent.

Half the reported value. Deliberately loose: Round 04 measured its own tokenize
standard deviation at 32% of the mean on this machine, so a tighter tolerance
would report normal variance as contradiction. Anything outside it is reported
as drift, which is also not a failure. It is a statement that the figure is not
a point value."""

HUDHAA_VARIANTS = (
    chr(0x2018),
    chr(0x2019),
    chr(0x02BC),
    chr(0x02BB),
    chr(0x00B4),
    chr(0x0060),
    chr(0x2032),
)
"""Every apostrophe variant ``OromoNormalizer`` folds onto the ASCII hudhaa.

Listed here rather than imported so the count this script reports is not
produced by the same table the normalizer uses."""

VOCABULARY_PROBES = ("ሰላም", "ነህ", "mana", "jaa", "nagaa", "ጤና", "dhufe", "በጣም")

REPORTED_VOCABULARY_SIZES = {
    "bpe-joint-2000": 2_000,
    "bpe-joint-4000": 4_000,
    "bpe-joint-4000-balanced": 4_000,
    "bpe-joint-8000": 8_000,
    "bpe-joint-16000": 16_000,
    "unigram-joint-2000": 2_000,
    "unigram-joint-4000": 4_000,
    "unigram-joint-8000-soft-limit": SOFT_LIMIT_VOCABULARY,
    "unigram-joint-16000-soft-limit": SOFT_LIMIT_VOCABULARY,
}

CORRECTIONS: tuple[dict[str, str], ...] = (
    {
        "claim": "the raw corpus writes the hudhaa as U+2019 1,115 times",
        "appeared_in": (
            "docs/rounds/ROUND_04_REPORT.md, docs/research/tokenizer-comparison.md, "
            "docs/decisions/ADR-005-pretrained-tokenizer-retention.md, "
            "src/fidelqubee/tokenization/requirements.py"
        ),
        "corrected_to": (
            "U+2019 occurs 1,187 times across the 819 authorized raw Afaan Oromoo "
            "sides, in 1,183 word tokens, 560 distinct word types and 543 sentences"
        ),
        "why": (
            "1,115 appears only in hand-written prose and reproduces under no "
            "definition tried here: occurrences are 1,187, word tokens 1,183, "
            "strictly word-internal occurrences 1,164, and occurrences between two "
            "word characters 1,154. The evidence table itself sourced it to 'probe, "
            "quoted in tokenizer-comparison.md' rather than to an artifact, which "
            "is what made it worth re-measuring first."
        ),
    },
    {
        "claim": "U+2019 occurs 1,214 times in the raw Afaan Oromoo sides",
        "appeared_in": "docs/rounds/ROUND_04_REPORT.md",
        "corrected_to": (
            "1,214 is every non-ASCII hudhaa variant: U+2019 1,187 times plus U+2018 27 times"
        ),
        "why": (
            "The artifact field is non_ascii_hudhaa_characters, which counts seven "
            "variants. Attributing the total to one of them overstates U+2019 by 27 "
            "and makes the second variant present in the corpus invisible."
        ),
    },
    {
        "claim": "the holdout costs fitting on 655 pairs rather than 819",
        "appeared_in": "src/fidelqubee/governance/training_manifest.py",
        "corrected_to": "653 pairs, with 166 held out",
        "why": (
            "The partition is by hashed pair id, not by a quota, so the fitting "
            "portion is whatever the hash leaves. 653 is what it leaves and what "
            "every artifact records; 655 was in one docstring only."
        ),
    },
    {
        "claim": (
            "tokenizer construction 13.7 s, batching speedup 2.35x, construction "
            "cost 47,925 encodes, peak resident 1,304 MiB"
        ),
        "appeared_in": "docs/rounds/ROUND_04_REPORT.md, docs/rounds/ROUND_04_EVIDENCE.md",
        "corrected_to": (
            "run-dependent. Re-measured on the same machine: construction 11.5 to "
            "12.3 s, speedup 2.76x, 72,485 encodes, 1,299 MiB"
        ),
        "why": (
            "These are properties of this laptop under its load at the time, and "
            "Round 04 measured its own tokenize standard deviation at 32% of the "
            "mean. Reporting them as point values invites exactly the contradiction "
            "a re-run produces. The 47,925 figure is a ratio of two independently "
            "varying timings, so it drifts further than either: 51% against 7% and "
            "17%. Ranges, not points."
        ),
    },
    {
        "claim": "amh_Ethi is token 256,010 and gaz_Latn is token 256,136",
        "appeared_in": (
            "docs/rounds/ROUND_04_REPORT.md, docs/rounds/ROUND_04_EVIDENCE.md, "
            "docs/architecture/model-input-contract.md, "
            "docs/research/mbart-adaptation.md, "
            "src/fidelqubee/tokenization/merge.py, and every Round 04 artifact"
        ),
        "corrected_to": (
            "amh_Ethi is 256,009 and gaz_Latn is 256,135. Round 04's ids were every "
            "language code shifted by one: 256,010 is apc_Arab, North Levantine "
            "Arabic, and 256,136 is ory_Orya, Odia"
        ),
        "why": (
            "This is a defect and not a transcription error. Round 02 pinned "
            "sentencepiece.bpe.model, tokenizer_config.json and "
            "special_tokens_map.json but not tokenizer.json, so Transformers had to "
            "rebuild the tokenizer, and the pinned config's "
            "additional_special_tokens: null dropped all 202 codes. Round 04's "
            "repair reinstated them as additional_special_tokens, which registers "
            "them after <mask> has already taken 256001, putting the codes at "
            "256002-256203 instead of the published 256001-256202. A training run "
            "built on it would condition the encoder on Arabic while feeding it "
            "Amharic and ask the decoder for Odia while scoring against Afaan "
            "Oromoo. Every Round 04 check passed: len() was 256,204, no code "
            "resolved to <unk>, the ids were stable across loads and across a "
            "save/reload, and the batch contract placed the declared ids correctly "
            "-- a uniform shift satisfies all of that. The fix is to pin "
            "tokenizer.json, which is part of the checkpoint and needs no "
            "reconstruction. Every tokenizer measurement in Round 04 survives: the "
            "two tokenizers share one SentencePiece model, content piece ids are "
            "byte-identical, and fertility is 2.2666 and 2.2723 either way."
        ),
    },
)
"""Round 04 claims this pass found unsupported, and what replaced them.

Every entry was found by re-measuring, and each one lived only in prose: no
artifact carried the figure being corrected."""


@dataclass(frozen=True, slots=True)
class Check:
    """One Round 04 claim, against what this script measured."""

    claim: str
    reported: object
    measured: object
    method: str
    source: str
    run_dependent: bool = False

    @property
    def verdict(self) -> str:
        if self.measured is None:
            return "ABSENT"
        if self.reported == self.measured:
            return "REPRODUCED"
        if self.run_dependent:
            return "DRIFT" if self._within_tolerance() else "DRIFT_BEYOND_TOLERANCE"
        return "CONTRADICTED"

    def _within_tolerance(self) -> bool:
        reported, measured = self.reported, self.measured
        if isinstance(reported, bool) or isinstance(measured, bool):
            return False
        if not isinstance(reported, int | float) or not isinstance(measured, int | float):
            return False
        if reported == 0:
            return measured == 0
        return abs(measured - reported) / abs(reported) <= TIMING_TOLERANCE

    @property
    def fails(self) -> bool:
        return self.verdict == "CONTRADICTED"

    def describe(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "claim": self.claim,
            "reported": self.reported,
            "measured": self.measured,
            "method": self.method,
            "source": self.source,
            "verdict": self.verdict,
        }
        if self.run_dependent:
            payload["run_dependent"] = True
            payload["tolerance"] = TIMING_TOLERANCE
            reported, measured = self.reported, self.measured
            if (
                isinstance(reported, int | float)
                and isinstance(measured, int | float)
                and not isinstance(reported, bool)
                and reported
            ):
                payload["relative_change"] = round((measured - reported) / reported, 4)
        return payload


def _read(path: Path) -> dict[str, object]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _dig(payload: object, *keys: object) -> object:
    """Follow a path through nested JSON, returning ``None`` where it breaks.

    ``None`` rather than raising, so a missing measurement is reported as ABSENT
    alongside everything else instead of ending the run at the first gap.
    """
    current = payload
    for key in keys:
        if isinstance(current, dict) and isinstance(key, str):
            if key not in current:
                return None
            current = current[key]
        elif isinstance(current, list) and isinstance(key, int) and key < len(current):
            current = current[key]
        else:
            return None
    return current


def _rows(payload: object) -> list[dict[str, object]]:
    if not isinstance(payload, list):
        return []
    return [dict(row) for row in payload if isinstance(row, dict)]


def _words(text: str) -> list[str]:
    """Whitespace-delimited tokens, which is what Round 04 counted as words.

    Reimplemented here rather than imported, so a defect in the shared word
    counter cannot reproduce itself through this verification.
    """
    return [w for w in text.split() if w]


def _content_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """The ids Round 04's comparison counted: content pieces, no special tokens.

    ``add_special_tokens=True`` prepends the language token and appends EOS,
    which moves Amharic's p95 from 84 to 91. The first version of this script
    included them and read the difference as a contradiction.
    """
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _percentile(ordered: Sequence[int], fraction: float) -> int:
    """Round 04's percentile: index ``int(f * (n - 1))`` of the sorted values."""
    if not ordered:
        return 0
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def rebuild_manifest(
    corpus: Path, benchmarks: Path, decisions: Path
) -> training_manifest.TrainingManifest:
    """Resolve the authorized training corpus from the corpus file, not the artifact."""
    parsed = licensing.parse_decisions(json.loads(decisions.read_text(encoding="utf-8")))
    records = list(read_jsonl(corpus))
    reserved = training_manifest.load_reserved_sentences(benchmarks)
    return training_manifest.build(
        records,
        REGISTRY,
        reserved,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_path=str(corpus),
        decisions=parsed,
    )


def partition(manifest: training_manifest.TrainingManifest) -> tuple[list[int], list[int]]:
    """Reproduce the fitting/development partition from pair ids alone.

    The rule is restated here from its documented description, SHA-256 of the
    pair id, first four bytes big-endian, into the development side when below
    ``fraction x 2**32``, rather than calling
    :func:`fidelqubee.governance.training_manifest.partition`, so a change to
    the implementation shows up as a differing count instead of following this
    check along.

    **The first version of this function guessed the rule** as eight bytes
    modulo 100 and produced 647/172 against the reported 653/166. The guess was
    wrong, not the report; reading the implementation settled it. Recorded
    because a verification script that guesses its reference is how a correct
    measurement comes to be contradicted.
    """
    threshold = int(training_manifest.TOKENIZER_DEVELOPMENT_FRACTION * (1 << 32))
    fit: list[int] = []
    dev: list[int] = []
    for index, pair_id in enumerate(manifest.pair_ids):
        bucket = int.from_bytes(hashlib.sha256(pair_id.encode()).digest()[:4], "big")
        (dev if bucket < threshold else fit).append(index)
    return fit, dev


def manifest_checks(
    manifest: training_manifest.TrainingManifest,
    fit_index: Sequence[int],
    dev_index: Sequence[int],
) -> list[Check]:
    """Authorization counts, the content hash and the fit/development partition."""
    refusals = manifest.refusal_totals()
    return [
        Check("corpus records", 14_236, manifest.corpus_records, "recomputed", "corpus.jsonl"),
        Check("authorized training pairs", 819, manifest.authorized_pairs, "recomputed", "rebuild"),
        Check(
            "authorized sentence sides",
            1_638,
            manifest.authorized_sentences,
            "recomputed",
            "rebuild",
        ),
        Check(
            "authorized Amharic sides equal authorized Afaan Oromoo sides",
            True,
            len(manifest.amharic) == len(manifest.oromo) == manifest.authorized_pairs,
            "recomputed",
            "rebuild",
        ),
        Check(
            "authorized manifest content hash",
            "efe240943a1744112a3c104f4e2cd9c2cd7cf100907876b5e9367e018b1a6b93",
            manifest.content_hash,
            "recomputed",
            "rebuild",
        ),
        Check(
            "permission-unresolved refusals",
            11_251,
            refusals.get("training_permission_unresolved"),
            "recomputed",
            "rebuild",
        ),
        Check(
            "held-out-split refusals",
            3_304,
            refusals.get("held_out_split"),
            "recomputed",
            "rebuild",
        ),
        Check(
            "reserved-benchmark refusals",
            0,
            refusals.get("reserved_benchmark"),
            "recomputed",
            "rebuild",
        ),
        Check(
            "reserved sentences the exclusion gate runs against",
            4_018,
            manifest.reserved_sentence_count,
            "recomputed",
            "flores200.jsonl",
        ),
        Check(
            "authorized corpus is insufficient for custom vocabulary",
            False,
            manifest.sufficient_for_custom_vocabulary,
            "recomputed",
            "rebuild",
        ),
        Check("fitting portion pairs", 653, len(fit_index), "recomputed", "pair-id partition"),
        Check("development holdout pairs", 166, len(dev_index), "recomputed", "pair-id partition"),
        Check(
            "partition is disjoint and covering",
            True,
            not (set(fit_index) & set(dev_index))
            and len(fit_index) + len(dev_index) == manifest.authorized_pairs,
            "recomputed",
            "pair-id partition",
        ),
    ]


def load_defect_checks() -> tuple[PreTrainedTokenizerBase, list[Check]]:
    """Reproduce Round 04's language-token load defect and its repair."""
    # The defect is a property of Round 02's partial artifact set, not of the
    # loader, so it is reproduced against a copy of that set rather than against
    # the pinned directory, which now carries tokenizer.json and loads correctly.
    with tempfile.TemporaryDirectory() as scratch:
        partial = Path(scratch)
        for name in REQUIRED_NLLB_FILES:
            if name != "tokenizer.json":
                shutil.copy(NLLB_DIR / name, partial / name)
        naive = NllbTokenizer.from_pretrained(str(partial), local_files_only=True)
        shifted_ids = reconstruct_without_tokenizer_json(partial)[1]
        rejected = False
        try:
            load_nllb(partial)
        except IncompleteArtifactSetError:
            rejected = True

    checks = [
        Check(
            "naive load of the partial artifact set reports len()",
            NAIVE_NLLB_LENGTH,
            len(naive),
            "recomputed",
            "Round 02's three files, no tokenizer.json",
        ),
        Check(
            "naive load resolves amh_Ethi to the unknown token",
            True,
            naive.convert_tokens_to_ids(AMHARIC) == naive.unk_token_id,
            "recomputed",
            "Round 02's three files, no tokenizer.json",
        ),
        Check(
            "naive load resolves gaz_Latn to the unknown token",
            True,
            naive.convert_tokens_to_ids(GAZ) == naive.unk_token_id,
            "recomputed",
            "Round 02's three files, no tokenizer.json",
        ),
        Check(
            "Round 04's repair of the partial set shifts amh_Ethi to apc_Arab's id",
            256_010,
            shifted_ids[AMHARIC],
            "recomputed",
            "reconstruct_without_tokenizer_json",
        ),
        Check(
            "Round 04's repair of the partial set shifts gaz_Latn to ory_Orya's id",
            256_136,
            shifted_ids[GAZ],
            "recomputed",
            "reconstruct_without_tokenizer_json",
        ),
        Check(
            "the partial artifact set is now refused rather than reconstructed",
            True,
            rejected,
            "recomputed",
            "load_nllb raises IncompleteArtifactSetError",
        ),
    ]

    started = time.perf_counter()
    tokenizer, diagnostic = load_nllb()
    construction_seconds = time.perf_counter() - started

    first = [tokenizer.convert_tokens_to_ids(tokenizer.tokenize(p)) for p in VOCABULARY_PROBES]
    second, _ = load_nllb()
    again = [second.convert_tokens_to_ids(second.tokenize(p)) for p in VOCABULARY_PROBES]

    checks += [
        Check(
            "repaired NLLB load reports len()",
            EXPECTED_NLLB_LENGTH,
            len(tokenizer),
            "recomputed",
            "load_nllb",
        ),
        Check(
            "language codes needing reinstatement",
            0,
            diagnostic.codes_reinstated,
            "recomputed",
            "load_nllb; 202 before tokenizer.json was pinned",
        ),
        Check(
            "amh_Ethi token id",
            256_009,
            token_id(tokenizer, AMHARIC),
            "recomputed",
            "load_nllb; Round 04 reported 256,010, which is apc_Arab",
        ),
        Check(
            "gaz_Latn token id",
            256_135,
            token_id(tokenizer, GAZ),
            "recomputed",
            "load_nllb; Round 04 reported 256,136, which is ory_Orya",
        ),
        Check(
            "every published language id agrees with the checkpoint",
            PUBLISHED_LANGUAGE_IDS,
            verify_language_ids(tokenizer),
            "recomputed",
            "load_nllb against tokenizer.json at the pinned revision",
        ),
        Check(
            "the two language ids are distinct",
            True,
            token_id(tokenizer, AMHARIC) != token_id(tokenizer, GAZ),
            "recomputed",
            "load_nllb",
        ),
        Check(
            "sentencepiece.bpe.model sha256",
            "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a",
            diagnostic.model_file_sha256,
            "recomputed",
            "sha256 of the pinned artifact",
        ),
        Check(
            "vocabulary ids stable across two fresh loads",
            True,
            first == again,
            "recomputed",
            f"{len(VOCABULARY_PROBES)} probes",
        ),
        Check(
            "tokenizer construction seconds",
            13.7,
            round(construction_seconds, 4),
            "recomputed",
            "one construction, this run; superseded by the tokenizer.json fix, "
            "which loads the published fast tokenizer instead of converting the "
            "SentencePiece proto, so this is now a different operation and not a "
            "faster one",
            run_dependent=True,
        ),
    ]
    return tokenizer, checks


def fertility_checks(
    tokenizer: PreTrainedTokenizerBase,
    dev_amharic: Sequence[str],
    dev_oromo: Sequence[str],
) -> list[Check]:
    """Per-language fertility and sequence length, recomputed on the holdout."""
    checks: list[Check] = []
    unknown_total = 0
    expected = {AMHARIC: (2.2666, 84), GAZ: (2.2723, 89)}
    for language, sentences in ((AMHARIC, dev_amharic), (GAZ, dev_oromo)):
        conditioned(tokenizer, source=language)
        words = sum(len(_words(s)) for s in sentences)
        lengths: list[int] = []
        for sentence in sentences:
            ids = _content_ids(tokenizer, sentence)
            lengths.append(len(ids))
            unknown_total += sum(1 for i in ids if i == tokenizer.unk_token_id)
        reported_fertility, reported_p95 = expected[language]
        checks += [
            Check(
                f"NLLB fertility, {language}, development holdout",
                reported_fertility,
                round(sum(lengths) / words, 4) if words else 0.0,
                "recomputed",
                f"{len(sentences)} sentences",
            ),
            Check(
                f"p95 content sequence length, {language}, development holdout",
                reported_p95,
                _percentile(sorted(lengths), 0.95),
                "recomputed",
                f"{len(sentences)} sentences",
            ),
        ]
    checks.append(
        Check(
            "unknown tokens on the development holdout",
            0,
            unknown_total,
            "recomputed",
            "both languages",
        )
    )
    return checks


def vocabulary_checks(artifacts: Path, training_art: dict[str, object]) -> list[Check]:
    """Fitted vocabulary sizes off the .model files, and the embedding arithmetic."""
    tokenizer_dir = artifacts / "tokenizers"
    sizes: dict[str, int] = {}
    for model in sorted(tokenizer_dir.glob("*.model")):
        processor = spm.SentencePieceProcessor()
        processor.Load(str(model))
        sizes[model.stem] = int(processor.GetPieceSize())

    checks = [
        Check(
            f"achieved vocabulary size, {name}",
            expected,
            sizes.get(name),
            "recomputed",
            f"{name}.model",
        )
        for name, expected in REPORTED_VOCABULARY_SIZES.items()
    ]
    outcomes = _rows(training_art.get("outcomes"))
    checks += [
        Check(
            "configurations trained",
            9,
            sum(1 for o in outcomes if o.get("status") == "trained"),
            "artifact",
            "tokenizer-training.json",
        ),
        Check(
            "configurations infeasible",
            4,
            sum(1 for o in outcomes if o.get("status") == "infeasible"),
            "artifact",
            "tokenizer-training.json",
        ),
        Check(
            "fitted .model files on disk",
            9,
            len(list(tokenizer_dir.glob("*.model"))),
            "recomputed",
            "artifacts/round04/tokenizers",
        ),
        Check(
            "the two soft-limit runs share one vocabulary",
            True,
            sizes.get("unigram-joint-8000-soft-limit")
            == sizes.get("unigram-joint-16000-soft-limit")
            == SOFT_LIMIT_VOCABULARY,
            "recomputed",
            "both .model files",
        ),
    ]
    for name, vocabulary, millions in (
        ("nllb-200", 256_204, 262.35),
        ("mbart-50", 250_054, 256.06),
        ("custom bpe-joint-16000", 16_000, 16.38),
    ):
        checks.append(
            Check(
                f"embedding parameters, {name}, millions at d_model 1024",
                millions,
                embedding_cost(vocabulary).get("embedding_parameters_millions"),
                "recomputed",
                f"{vocabulary} x 1024",
            )
        )
    return checks


def hudhaa_checks(
    tokenizer: PreTrainedTokenizerBase,
    raw_oromo: Sequence[str],
    norm_art: dict[str, object],
) -> list[Check]:
    """The apostrophe finding, recounted from the raw corpus.

    Both corrected hudhaa figures live here: 1,187 U+2019 occurrences against
    the 1,115 that prose reported, and the 1,214 total decomposed into the two
    variants the corpus actually contains.
    """
    variants = set(HUDHAA_VARIANTS)
    non_ascii = sum(1 for s in raw_oromo for c in s if c in variants)
    u2019 = sum(s.count(chr(0x2019)) for s in raw_oromo)
    u2018 = sum(s.count(chr(0x2018)) for s in raw_oromo)
    word_tokens = sum(1 for s in raw_oromo for w in s.split() if chr(0x2019) in w)

    normalizer = OromoNormalizer()
    conditioned(tokenizer, source=GAZ)
    unknown = sum(
        sum(1 for i in _content_ids(tokenizer, s) if i == tokenizer.unk_token_id) for s in raw_oromo
    )

    def survives(text: str) -> bool:
        decoded = str(tokenizer.decode(_content_ids(tokenizer, text), skip_special_tokens=True))
        return decoded.strip() == text.strip()

    raw_round_trips = sum(1 for s in raw_oromo if survives(s))
    folded = [normalizer(s) for s in raw_oromo]
    folded_round_trips = sum(1 for s in folded if survives(s))

    return [
        Check(
            "non-ASCII hudhaa characters in raw authorized Afaan Oromoo",
            1_214,
            non_ascii,
            "recomputed",
            "raw_om over 819 pairs",
        ),
        Check(
            "U+2019 occurrences in raw authorized Afaan Oromoo",
            1_187,
            u2019,
            "recomputed",
            "raw_om over 819 pairs; the corrected form of the 1,115 claim",
        ),
        Check(
            "U+2018 occurrences in raw authorized Afaan Oromoo",
            27,
            u2018,
            "recomputed",
            "raw_om over 819 pairs; the remainder of the 1,214",
        ),
        Check(
            "the two variants account for the whole 1,214",
            1_214,
            u2019 + u2018,
            "recomputed",
            "1187 + 27",
        ),
        Check(
            "word tokens containing U+2019",
            1_183,
            word_tokens,
            "recomputed",
            "raw_om over 819 pairs",
        ),
        Check(
            "unknown tokens NLLB emits over the 819 raw Afaan Oromoo sides",
            1_308,
            unknown,
            "recomputed",
            "raw_om over 819 pairs",
        ),
        Check(
            "raw Afaan Oromoo sentences surviving an NLLB round trip",
            268,
            raw_round_trips,
            "recomputed",
            "819 raw sentences",
        ),
        Check(
            "conservatively normalized sentences surviving a round trip",
            819,
            folded_round_trips,
            "recomputed",
            "819 folded sentences",
        ),
        Check(
            "the fold leaves no non-ASCII apostrophe behind",
            True,
            not any(c in variants for s in folded for c in s) and HUDHAA == "'",
            "recomputed",
            "OromoNormalizer over 819 sentences",
        ),
        Check(
            "velar-h characters in the authorized Amharic",
            0,
            _dig(norm_art, "rule_reach", "velar_h_characters"),
            "artifact",
            "normalization-tokenization.json",
        ),
    ]


def artifact_checks(artifacts: Path) -> list[Check]:
    """Values too expensive to recompute, read and checked for internal consistency."""
    compat_art = _read(artifacts / "model-compatibility.json")
    perf_art = _read(artifacts / "tokenizer-performance.json")
    mutation_art = _read(artifacts / "mutation-campaign.json")
    audit_art = _read(artifacts / "pretrained-audit.json")
    comparison_art = _read(artifacts / "tokenizer-comparison.json")

    strategies = _rows(_dig(compat_art, "phase_j_gradient_flow", "strategies"))
    usable = [s for s in strategies if s.get("usable_for_new_language_tokens") is True]
    peak = perf_art.get("peak_resident_bytes")
    relocation = ("phase_i_vocabulary_extension", "relocation_the_merge_forces")
    return [
        Check(
            "gradient strategies measured",
            3,
            len(strategies),
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "exactly one gradient strategy is usable",
            1,
            len(usable),
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "the usable strategy is the masked tied embedding",
            "lora_plus_masked_tied_embedding",
            usable[0].get("strategy") if usable else None,
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "new-row gradient norm under the usable strategy",
            1.917023,
            usable[0].get("new_rows_gradient_norm") if usable else None,
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "pretrained-row gradient norm under the usable strategy",
            0.0,
            usable[0].get("pretrained_rows_gradient_norm") if usable else None,
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "amh_Ethi after the proto merge",
            257_415,
            _dig(compat_art, *relocation, "project_tokens", "amh_Ethi", "new_id"),
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "ids the proto merge relocates",
            203,
            _dig(compat_art, *relocation, "tokens_relocated"),
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "the shift the merge applies",
            1_406,
            _dig(compat_art, *relocation, "shift"),
            "artifact",
            "model-compatibility.json",
        ),
        Check(
            "mutations caught",
            7,
            mutation_art.get("caught"),
            "artifact",
            "mutation-campaign.json",
        ),
        Check(
            "mutations attempted",
            7,
            mutation_art.get("total"),
            "artifact",
            "mutation-campaign.json",
        ),
        Check(
            "Round 02 NLLB fertility reproduced exactly",
            True,
            _dig(audit_art, "round02_reproduction", "reproduced_exactly"),
            "artifact",
            "pretrained-audit.json",
        ),
        Check(
            "aggregate NLLB fertility on the holdout",
            2.2696,
            _dig(comparison_art, "aggregate", "nllb-200 (pretrained)", "tokens_per_word"),
            "artifact",
            "tokenizer-comparison.json",
        ),
        Check(
            "batching speedup over a per-sentence loop",
            2.35,
            _dig(perf_art, "batching", "speedup"),
            "artifact",
            "tokenizer-performance.json",
            run_dependent=True,
        ),
        Check(
            "construction cost expressed in sentence encodes",
            47_925,
            _dig(perf_art, "initialization_cost", "encodes_equivalent_to_one_construction"),
            "artifact",
            "tokenizer-performance.json",
            run_dependent=True,
        ),
        Check(
            "peak resident memory, MiB",
            1_304,
            round(peak / 1_048_576) if isinstance(peak, int) else None,
            "artifact",
            "tokenizer-performance.json",
            run_dependent=True,
        ),
    ]


MARKERS = {
    "REPRODUCED": "ok  ",
    "CONTRADICTED": "FAIL",
    "ABSENT": "----",
    "DRIFT": "drft",
    "DRIFT_BEYOND_TOLERANCE": "DRFT",
}


def report(checks: Sequence[Check]) -> dict[str, int]:
    """Print every check and return the tally by verdict."""
    tally: dict[str, int] = {}
    for check in checks:
        tally[check.verdict] = tally.get(check.verdict, 0) + 1
    width = max(len(c.claim) for c in checks)
    print()
    for check in checks:
        print(
            f"  {MARKERS[check.verdict]} {check.claim:<{width}}  "
            f"reported={check.reported!r} measured={check.measured!r} [{check.method}]"
        )
    print()
    print(f"  {len(checks)} checks: " + ", ".join(f"{k}={v}" for k, v in sorted(tally.items())))
    recomputed = sum(1 for c in checks if c.method == "recomputed")
    print(f"  {recomputed} recomputed here, {len(checks) - recomputed} read from the artifact")
    print(f"  {len(CORRECTIONS)} Round 04 claims corrected:")
    for correction in CORRECTIONS:
        print(f"    - {correction['claim']}")
        print(f"      -> {correction['corrected_to']}")
    return tally


def collect(args: argparse.Namespace) -> list[Check]:
    """Every check, in the order the report prints them."""
    print("rebuilding the training manifest from the corpus ...")
    manifest = rebuild_manifest(args.corpus, args.benchmarks, args.decisions)
    fit_index, dev_index = partition(manifest)
    checks = manifest_checks(manifest, fit_index, dev_index)

    print("reproducing the NLLB language-token load defect ...")
    tokenizer, defects = load_defect_checks()
    checks += defects

    print("recomputing fertility and sequence length on the development holdout ...")
    checks += fertility_checks(
        tokenizer,
        [manifest.amharic[i] for i in dev_index],
        [manifest.oromo[i] for i in dev_index],
    )

    print("reading fitted vocabulary sizes off the .model files ...")
    checks += vocabulary_checks(args.artifacts, _read(args.artifacts / "tokenizer-training.json"))

    print("recounting the hudhaa in the raw authorized Afaan Oromoo ...")
    by_id = {r.pair_id: r for r in read_jsonl(args.corpus)}
    raw_oromo = [by_id[p].raw_om for p in manifest.pair_ids if p in by_id]
    checks += hudhaa_checks(
        tokenizer, raw_oromo, _read(args.artifacts / "normalization-tokenization.json")
    )

    checks += artifact_checks(args.artifacts)
    checks.append(
        Check(
            "manifest artifact agrees with the rebuild on authorized pairs",
            manifest.authorized_pairs,
            _read(args.artifacts / "training-manifest.json").get("authorized_pairs"),
            "artifact",
            "training-manifest.json",
        )
    )
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument(
        "--decisions", type=Path, default=Path("data/configs/rights-decisions.json")
    )
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/round04"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round05/round04-verification.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    checks = collect(args)
    tally = report(checks)
    recomputed = sum(1 for c in checks if c.method == "recomputed")

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "what_recomputed_means": (
            "Derived in this script from the corpus, the pinned tokenizer files or "
            "arithmetic, without reading the Round 04 artifact. A reproduced "
            "recomputed check is independent evidence."
        ),
        "what_artifact_means": (
            "Read from artifacts/round04 and checked for internal consistency. It "
            "reproduces the artifact, not the measurement, and is labelled so."
        ),
        "run_dependent_policy": (
            "Timings and peak resident memory are properties of this machine under "
            f"load. They are compared under a {TIMING_TOLERANCE:.0%} tolerance, "
            "never fail the run, and are reported with both figures."
        ),
        "corrections": list(CORRECTIONS),
        "tally": tally,
        "recomputed_checks": recomputed,
        "artifact_checks": len(checks) - recomputed,
        "checks": [c.describe() for c in checks],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  written: {args.out}")

    return 1 if any(c.fails for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
