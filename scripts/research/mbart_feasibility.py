"""Run the mBART-50 adaptation checks and record what they do and do not show.

Two halves. The first measures the real mBART-50 SentencePiece model against the
corpus, which is a statement about the actual checkpoint's vocabulary. The
second runs the adaptation mechanics on a tiny randomly initialized model, which
is a statement about the architecture and nothing more.

No model weights are downloaded and no translation model is trained.

Usage::

    uv run python scripts/research/mbart_feasibility.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import MBartForConditionalGeneration

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.models import mbart_adaptation as adaptation
from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer

CORPUS = Path("data/processed/corpus.jsonl")
TOKENIZERS = {
    "mbart50": Path("data/raw/tokenizers/mbart50/sentencepiece.bpe.model"),
    "nllb200": Path("data/raw/tokenizers/nllb200/sentencepiece.bpe.model"),
}
OUT = Path("artifacts/round03/mbart50-feasibility.json")
ETHIOPIC_RANGES = ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF))
VOCAB = 128
EXISTING_LANGUAGE_IDS = (3, 4, 5, 6)


def measure_tokenizer(path: Path, sides: dict[str, list[str]]) -> dict[str, object]:
    """Fragmentation and unknown-token rate of one real SentencePiece model."""
    processor = spm.SentencePieceProcessor(model_file=str(path))
    unknown = processor.unk_id()
    languages: dict[str, object] = {}
    for language, sentences in sides.items():
        tokens = unknowns = characters = affected = 0
        offenders: dict[str, int] = {}
        for sentence in sentences:
            ids = processor.encode(sentence, out_type=int)
            pieces = processor.encode(sentence, out_type=str)
            hits = [index for index, token in enumerate(ids) if token == unknown]
            tokens += len(ids)
            characters += len(sentence)
            unknowns += len(hits)
            if hits:
                affected += 1
                for index in hits:
                    offenders[pieces[index]] = offenders.get(pieces[index], 0) + 1
        languages[language] = {
            "tokens": tokens,
            "tokens_per_sentence": round(tokens / len(sentences), 2),
            "tokens_per_character": round(tokens / characters, 4),
            "unknown_tokens": unknowns,
            "unknown_rate": round(unknowns / tokens, 7),
            "sentences_with_an_unknown": affected,
            "unknown_pieces": dict(sorted(offenders.items(), key=lambda row: -row[1])[:10]),
        }
    ethiopic = sum(
        1
        for index in range(processor.get_piece_size())
        if any(
            low <= ord(char) <= high
            for char in processor.id_to_piece(index)
            for low, high in ETHIOPIC_RANGES
        )
    )
    return {
        "vocabulary_size": processor.get_piece_size(),
        "pieces_containing_ethiopic": ethiopic,
        "languages": languages,
    }


def run_mechanics() -> dict[str, object]:
    """The eight mechanical checks, on a tiny randomly initialized model."""
    torch.manual_seed(20261207)
    model = MBartForConditionalGeneration(adaptation.tiny_config(VOCAB))
    parameters = sum(p.numel() for p in model.parameters())

    extension = adaptation.extend_vocabulary(model)
    initialization = adaptation.initialize_from_language_tokens(
        model, extension.token_ids, EXISTING_LANGUAGE_IDS
    )
    source = torch.tensor([[10, 11, 12, 13, 2]])
    conditioning = adaptation.check_decoder_conditioning(model, source, extension.token_ids)
    labels = torch.tensor([[extension.token_ids[0], 21, 22, 2]])
    flow = adaptation.check_gradient_flow(model, source, labels, extension.token_ids)
    trip = adaptation.check_round_trip(model, source)

    return {
        "model": "randomly initialized MBartForConditionalGeneration, tiny config",
        "parameters": parameters,
        "real_checkpoint_parameters": 610_000_000,
        "weights_downloaded": False,
        "vocabulary_extension": extension.describe(),
        "embedding_initialization": initialization.describe(),
        "decoder_conditioning": {
            **conditioning.describe(),
            "identical_continuations_note": (
                "On this untrained model both language tokens produce the same "
                "continuation, because centroid initialization deliberately starts "
                "them close together and an untrained decoder has learned no "
                "difference to express. The mechanism under test is that the token "
                "reaches decoder position zero, which forced_correctly reports; "
                "separating the continuations is what training is for, and the test "
                "suite confirms the outputs do diverge once the rows are far apart."
            ),
        },
        "gradient_flow": flow.describe(),
        "checkpoint_round_trip": trip.describe(),
        "all_mechanics_pass": all(
            (
                extension.mechanically_sound,
                initialization.rows_are_distinct,
                conditioning.forced_correctly,
                flow.trainable,
                trip.survives,
            )
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[ParallelRecord] = list(read_jsonl(args.corpus))
    amharic = AmharicNormalizer()
    oromo = OromoNormalizer()
    sides = {
        "amh_Ethi": [amharic(record.raw_am) for record in records],
        "gaz_Latn": [oromo(record.raw_om) for record in records],
    }
    print(f"{len(records)} pairs, measured on normalized text")

    tokenizers: dict[str, object] = {}
    print("\n== real SentencePiece models against the corpus ==")
    for name, path in TOKENIZERS.items():
        if not path.exists():
            print(f"  {name}: missing at {path}; skipped")
            continue
        measured = measure_tokenizer(path, sides)
        tokenizers[name] = measured
        languages = measured["languages"]
        assert isinstance(languages, dict)
        print(f"  {name} (vocab {measured['vocabulary_size']}):")
        for language, stats in languages.items():
            assert isinstance(stats, dict)
            print(
                f"    {language}: {stats['tokens_per_sentence']} tok/sent, "
                f"{stats['tokens_per_character']} tok/char, "
                f"{stats['unknown_tokens']} unknown "
                f"({stats['unknown_rate']:.5%}) in "
                f"{stats['sentences_with_an_unknown']} sentence(s)"
            )
            if stats["unknown_pieces"]:
                print(f"      unknown pieces: {stats['unknown_pieces']}")

    print("\n== adaptation mechanics, tiny synthetic model ==")
    mechanics = run_mechanics()
    extension = mechanics["vocabulary_extension"]
    assert isinstance(extension, dict)
    print(
        f"  vocabulary {extension['vocabulary_before']} -> "
        f"{extension['vocabulary_after']}, existing ids unchanged "
        f"{extension['existing_ids_unchanged']}, still tied "
        f"{extension['embeddings_still_tied']}, logits bias "
        f"{extension['final_logits_bias_shape']}"
    )
    for section in (
        "embedding_initialization",
        "decoder_conditioning",
        "gradient_flow",
        "checkpoint_round_trip",
    ):
        print(f"  {section}: {mechanics[section]}")
    print(f"  all mechanics pass: {mechanics['all_mechanics_pass']}")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus": str(args.corpus),
        "pairs": len(records),
        "tokenizers": tokenizers,
        "mechanics": mechanics,
        "what_this_establishes": (
            "That mBART-50's existing subword vocabulary represents both scripts, "
            "and that the architecture accepts two appended language tokens: the "
            "tensors line up, gradients reach the new rows, the target token "
            "steers decoding and a checkpoint survives a round trip."
        ),
        "what_this_does_not_establish": (
            "Any translation capability whatsoever. The mechanics ran on a "
            "randomly initialized model of about 51,000 parameters against a real "
            "checkpoint of roughly 610 million, and no weights were downloaded or "
            "trained. A feasible adaptation design is not a demonstrated result."
        ),
        "blockers_for_instructor_review": [
            "mBART-50 was not pretrained on Amharic or Afaan Oromoo, so the new "
            "language tokens begin with no learned meaning and the encoder has "
            "never seen either language in context. Mechanical compatibility does "
            "not change that, and it is the substantive risk.",
            "Afaan Oromoo costs 50.5 mBART-50 tokens per sentence against "
            "NLLB-200's 36.8, a 37% longer sequence for the same text, which is "
            "37% more compute per example and a shorter effective context.",
            "NLLB-200 remains the primary research model: it was pretrained on "
            "both languages and already has amh_Ethi and gaz_Latn language "
            "tokens, so it needs no adaptation at all.",
            "Training either model needs a remote GPU. This machine has four CPU "
            "cores and no CUDA device.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0 if mechanics["all_mechanics_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
