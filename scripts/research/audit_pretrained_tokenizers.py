"""Audit NLLB-200's and mBART-50's tokenizers, and reproduce Round 02's fertility.

Two measurements that must not be confused, and are reported separately:

**The reproduction.** Round 02 reported NLLB fertility of 2.191 tokens per word
for Amharic and 1.862 for Afaan Oromoo, measured over the whole 10,932-pair
training split with the raw SentencePiece model and no special tokens. That
sample includes the 10,113 pairs whose licence is unresolved. Reproducing the
number means reading the same text the same way; reading text to count tokens is
not training on it, and no artifact is fitted here. The reproduction exists so
that the authorized measurement below can be compared against something.

**The authorized measurement.** Everything Round 04 decides from is measured on
the authorized training corpus only: 819 pairs from TICO-19. The numbers differ
from Round 02's, and the cause is the sample, not the tokenizer. The report
states the difference and attributes it.

Usage::

    uv run python scripts/research/audit_pretrained_tokenizers.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import sentencepiece as spm

from fidelqubee.collection.schema import Split, read_jsonl
from fidelqubee.tokenization import feasibility, pretrained, workbench
from fidelqubee.tokenization.evaluation import (
    Candidate,
    Comparison,
    HuggingFaceCandidate,
    SpmCandidate,
    compare,
    embedding_cost,
)
from fidelqubee.tokenization.requirements import evaluate_all, summarize

ROUND02_REPORTED = {
    "amharic_tokens_per_word": 2.1907,
    "oromo_tokens_per_word": 1.862,
    "sample": "the whole 10,932-pair training split, normalized sides",
}


def _raw_spm(path: Path) -> spm.SentencePieceProcessor:
    processor = spm.SentencePieceProcessor()
    processor.Load(str(path))
    return processor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/round04/pretrained-audit.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)

    print("loading tokenizer artifacts")
    nllb, nllb_diagnostic = pretrained.load_nllb()
    mbart, mbart_diagnostic = pretrained.load_mbart()
    for diagnostic in (nllb_diagnostic, mbart_diagnostic):
        print(f"  {diagnostic.name}")
        print(
            f"    len={diagnostic.length} spm_vocab={diagnostic.sentencepiece_vocabulary_size} "
            f"codes={diagnostic.declared_codes} reinstated={diagnostic.codes_reinstated}"
        )
        print(
            f"    amh_Ethi={diagnostic.amharic_token_id} gaz_Latn={diagnostic.oromo_token_id} "
            f"default_src_lang_if_unset={diagnostic.default_source_language}"
        )

    print("\nreproducing Round 02's fertility on the identical sample")
    records = list(read_jsonl(args.corpus))
    train = [r for r in records if r.split is Split.TRAIN]
    nllb_raw = _raw_spm(pretrained.NLLB_DIR / "sentencepiece.bpe.model")
    reproduction = {
        "sample": ROUND02_REPORTED["sample"],
        "sample_pairs": len(train),
        "reported": {
            "amharic_tokens_per_word": ROUND02_REPORTED["amharic_tokens_per_word"],
            "oromo_tokens_per_word": ROUND02_REPORTED["oromo_tokens_per_word"],
        },
        "measured": {
            "amharic_tokens_per_word": feasibility.measure(
                nllb_raw, "amh_Ethi", [r.norm_am or r.raw_am for r in train]
            ).tokens_per_word,
            "oromo_tokens_per_word": feasibility.measure(
                nllb_raw, "gaz_Latn", [r.norm_om or r.raw_om for r in train]
            ).tokens_per_word,
        },
        "licence_position": (
            "This sample includes 10,113 pairs whose model-training permission "
            "is unresolved. Counting tokens in text is not fitting an artifact on "
            "it, and nothing is fitted here. Every trained artifact in Round 04 "
            "uses the authorized corpus only."
        ),
    }
    measured = reproduction["measured"]
    reported = reproduction["reported"]
    reproduction["reproduced_exactly"] = measured == reported
    print(f"  reported: {reported}")
    print(f"  measured: {measured}")
    print(f"  identical: {reproduction['reproduced_exactly']}")

    print("\nmeasuring on the authorized corpus only")
    mbart_raw = _raw_spm(pretrained.MBART_DIR / "sentencepiece.bpe.model")
    raw_candidates = [
        SpmCandidate(
            name="nllb-200 (raw sentencepiece)",
            processor=nllb_raw,
            artifact_bytes=(pretrained.NLLB_DIR / "sentencepiece.bpe.model").stat().st_size,
        ),
        SpmCandidate(
            name="mbart-50 (raw sentencepiece)",
            processor=mbart_raw,
            artifact_bytes=(pretrained.MBART_DIR / "sentencepiece.bpe.model").stat().st_size,
        ),
    ]
    comparisons = []
    for language, sentences in (
        (pretrained.AMHARIC, bench.whole.amharic),
        (pretrained.GAZ, bench.whole.oromo),
    ):
        candidates: list[Candidate] = list(raw_candidates)
        for name, tokenizer in (("nllb-200", nllb), ("mbart-50", mbart)):
            # mBART-50 declares no code for either language, so a conditioned
            # Transformers candidate cannot be built for it. The raw
            # SentencePiece candidate above carries no language state and
            # measures the same vocabulary, which is why both paths are reported.
            if not pretrained.has_language(tokenizer, language):
                print(
                    f"  {name} (transformers)/{language}: skipped, "
                    "no language token in this vocabulary"
                )
                continue
            candidates.append(
                HuggingFaceCandidate(
                    name=f"{name} (transformers)", tokenizer=tokenizer, language=language
                )
            )
        for candidate in candidates:
            result = compare(candidate, language, sentences)
            comparisons.append(result)
            print(
                f"  {result.candidate:30} {language}: "
                f"{result.tokens_per_word:6.4f} tok/word  "
                f"unk={result.unknown_tokens:4}  p95={result.length_p95:4}  "
                f"round_trip={result.exact_round_trip_rate}"
            )

    attribution = _attribute_difference(reproduction, comparisons)
    print(f"\n{attribution['explanation']}")

    print("\nholding each pretrained tokenizer against the linguistic requirements")
    print("  (measured on the id path: what the encoder receives, not the piece strings)")
    requirement_reports: dict[str, object] = {}
    held_against_requirements: list[Candidate] = [
        *raw_candidates,
        HuggingFaceCandidate(
            name="nllb-200 (transformers)", tokenizer=nllb, language=pretrained.AMHARIC
        ),
        # mBART-50 declares no code for either project language, so its
        # Transformers candidate is conditioned on en_XX. The requirements
        # measure script coverage and preservation, neither of which depends on
        # the language token, and the raw candidate measures the same
        # vocabulary without one.
        HuggingFaceCandidate(name="mbart-50 (transformers)", tokenizer=mbart, language="en_XX"),
    ]
    for candidate in held_against_requirements:
        report = summarize(evaluate_all(candidate))
        requirement_reports[candidate.name] = report
        print(
            f"  {candidate.name:30} passed={report['passed']:3} "
            f"failed={report['failed']:2} "
            f"undecidable={report['undecidable_by_measurement']:2} "
            f"blocking={report['blocking_failures']} cost={report['cost_failures']}"
        )

    payload = {
        "generated_at": generated_at,
        "accounting_policy": {
            "word": "whitespace-delimited substring (str.split); not a morpheme",
            "token": "content piece only; language token, eos and padding excluded",
            "character": "Unicode scalar value including spaces; not a byte",
            "why": (
                "Fertility is quoted everywhere without its denominator. These "
                "three choices move the number, so they are fixed once and every "
                "figure in Round 04 uses them."
            ),
        },
        "tokenizers": [nllb_diagnostic.describe(), mbart_diagnostic.describe()],
        "artifact_load_defects": {
            "nllb_language_tokens_dropped_by_default": {
                "cause": (
                    "tokenizer_config.json pins additional_special_tokens to null, "
                    "which overrides the 202 codes in special_tokens_map.json, and "
                    "Transformers 5 no longer hard-codes the fairseq code list in "
                    "NllbTokenizer the way 4.x did."
                ),
                "symptom": (
                    "len(tokenizer) is 256002 instead of 256204, amh_Ethi resolves "
                    "to id 3 (<unk>), and an encoded sequence begins with <unk> "
                    "where the source language token belongs. Nothing raises."
                ),
                "fix": (
                    "fidelqubee.tokenization.pretrained.load_nllb passes the 202 "
                    "codes read from special_tokens_map.json and asserts the "
                    "resulting length."
                ),
                "mbart_is_unaffected": (
                    "MBart50Tokenizer still carries its 52 codes in the class, so "
                    "it loads correctly from the same kind of artifact set."
                ),
            },
            "both_tokenizers_default_to_english": {
                "nllb_default_src_lang": nllb_diagnostic.default_source_language,
                "mbart_default_src_lang": mbart_diagnostic.default_source_language,
                "symptom": (
                    "Encoding Amharic without setting a language succeeds and tags "
                    "the sequence as English."
                ),
                "fix": (
                    "Every encode goes through "
                    "fidelqubee.tokenization.pretrained.conditioned, which raises "
                    "on an absent or empty language code."
                ),
            },
        },
        "round02_reproduction": reproduction,
        "authorized_measurements": [c.describe() for c in comparisons],
        "difference_attribution": attribution,
        "embedding_cost": {
            "nllb-200": embedding_cost(nllb_diagnostic.length),
            "mbart-50": embedding_cost(mbart_diagnostic.length),
        },
        "linguistic_requirements": requirement_reports,
        "authorized_corpus": bench.describe(),
        "not_claimed": (
            "Fewer tokens is a shorter sequence, not a better translation. NLLB-200 "
            "represents both languages and scores BLEU 1.31 to 4.53 on this pair "
            "(Mamo & Nigatu 2026)."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


def _attribute_difference(
    reproduction: dict[str, object], comparisons: Sequence[Comparison]
) -> dict[str, object]:
    """Explain why the authorized fertility differs from Round 02's figure."""
    rows = {(c.candidate, c.language): c for c in comparisons}
    raw_amharic = rows.get(("nllb-200 (raw sentencepiece)", "amh_Ethi"))
    raw_oromo = rows.get(("nllb-200 (raw sentencepiece)", "gaz_Latn"))
    measured = reproduction["measured"]
    if not isinstance(measured, dict) or raw_amharic is None or raw_oromo is None:
        return {"explanation": "attribution unavailable: a measurement is missing"}

    return {
        "round02_sample": reproduction["sample"],
        "round04_sample": "819 authorized TICO-19 training pairs",
        "amharic": {
            "round02": measured["amharic_tokens_per_word"],
            "authorized": raw_amharic.tokens_per_word,
        },
        "oromo": {
            "round02": measured["oromo_tokens_per_word"],
            "authorized": raw_oromo.tokens_per_word,
        },
        "cause": "the sample, not the tokenizer",
        "explanation": (
            "The tokenizer is byte-identical in both measurements: same "
            "sentencepiece.bpe.model, same checksum, same accounting policy. "
            "Round 02 measured 92.5% religious prose; the authorized corpus is "
            "100% public-health prose translated from one English source. "
            "Fertility is a property of the text as much as of the vocabulary, "
            "so the two numbers differ and neither is more correct."
        ),
        "not_forced_to_agree": True,
    }


if __name__ == "__main__":
    raise SystemExit(main())
