"""Verify language conditioning, vocabulary extension and gradient flow.

Phases H, I and J in one script, because they share expensive setup: the
tokenizer artifacts, the tiny synthetic models, and the authorized sentences the
batch contract is checked on.

**No pretrained weights are downloaded.** Every model here is a tiny
``MBartConfig`` or ``M2M100Config`` instantiated from scratch with random
weights. That is enough to test an interface and not enough to test a
translation, and the two are not confused: a passing test below says the shapes,
ids, masks and gradients line up, and says nothing whatsoever about quality.

**The gradient question is the one that matters.** The brief asks whether newly
introduced embedding rows can actually receive gradients under a
parameter-efficient strategy. Three strategies are measured, not argued about.

Usage::

    uv run python scripts/research/verify_model_compatibility.py
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from fidelqubee.models import parameter_efficient as pe
from fidelqubee.tokenization import conditioning, extension, merge, pretrained, workbench

EXTENSION_WORDS = 2_000


def _phase_h(
    nllb: PreTrainedTokenizerBase,
    diagnostic: pretrained.LoadDiagnostic,
    amharic: Sequence[str],
    oromo: Sequence[str],
) -> dict[str, object]:
    """Language conditioning: arrangement, batch contract, leakage, save/reload.

    A function because ``main`` was over the statement budget, and because the
    three phases in this script are independent enough that one failing should
    be readable without scrolling past the other two.
    """
    print("phase H: language conditioning")
    arrangement = conditioning.arrangement(
        nllb,
        source=pretrained.AMHARIC,
        target=pretrained.GAZ,
        source_text=amharic[0],
        target_text=oromo[0],
    )
    print(f"  arrangement: {arrangement.describe()}")

    contracts = []
    for source, target in conditioning.DIRECTIONS:
        first, second = (amharic, oromo) if source == pretrained.AMHARIC else (oromo, amharic)
        contract = conditioning.check_batch(nllb, first, second, source=source, target=target)
        contracts.append(contract)
        print(
            f"  {source} -> {target}: holds={contract.holds} "
            f"src_lang_first={contract.every_sequence_starts_with_source_language} "
            f"tgt_lang_first={contract.every_label_starts_with_target_language} "
            f"eos={contract.every_sequence_ends_with_eos_before_padding} "
            f"mask_matches={contract.attention_mask_matches_padding} "
            f"labels_-100={contract.labels_pad_with_ignore_index} "
            f"truncated={contract.truncated_sequences}"
        )

    leakage = conditioning.alternating_directions(nllb, amharic, oromo, switches=24)
    print(
        f"  alternating directions: switches={leakage.switches} "
        f"sequences={leakage.sequences_checked} mismatches={leakage.mismatches} "
        f"leak_free={leakage.leak_free}"
    )

    with tempfile.TemporaryDirectory() as scratch:
        save_reload = conditioning.check_save_reload(nllb, scratch, amharic[0])
    print(
        f"  save and reload: len {save_reload.length_before}->{save_reload.length_after} "
        f"language_ids_preserved={save_reload.language_ids_preserved} "
        f"encoding_identical={save_reload.encoding_identical} "
        f"survives={save_reload.survives}"
    )
    return {
        "tokenizer": diagnostic.describe(),
        "arrangement": arrangement.describe(),
        "batch_contracts": [c.describe() for c in contracts],
        "mutable_language_state": leakage.describe(),
        "save_and_reload": save_reload.describe(),
        "mixed_direction_strategy": conditioning.mixed_direction_strategy(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/model-compatibility.json")
    )
    parser.add_argument(
        "--merged",
        type=Path,
        default=workbench.ARTIFACT_ROOT / "merged" / "nllb-plus-authorized.model",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)
    nllb, nllb_diagnostic = pretrained.load_nllb()

    amharic = list(bench.development.amharic[:16])
    oromo = list(bench.development.oromo[:16])

    phase_h = _phase_h(nllb, nllb_diagnostic, amharic, oromo)

    print("\nphase I: vocabulary extension that preserves token identity")
    words = workbench.frequent_authorized_words(bench, EXTENSION_WORDS)
    added_tokens, _ = pretrained.load_nllb()
    added_audit = extension.extend_tokenizer(
        added_tokens, words, name="nllb + added tokens", as_special=False
    )
    print(
        f"  add_tokens: len {added_audit.length_before}->{added_audit.length_after} "
        f"added={added_audit.tokens_added} ids_unchanged={added_audit.probe_ids_unchanged} "
        f"round_trip={added_audit.round_trip_preserved} holds={added_audit.holds}"
    )

    language_tokens, _ = pretrained.load_mbart()
    mbart_audit = extension.extend_tokenizer(
        language_tokens,
        [pretrained.AMHARIC, pretrained.GAZ],
        name="mbart + two language codes",
        as_special=True,
    )
    print(
        f"  mbart language codes: len {mbart_audit.length_before}->"
        f"{mbart_audit.length_after} new_ids={list(mbart_audit.new_token_ids)} "
        f"ids_unchanged={mbart_audit.probe_ids_unchanged} holds={mbart_audit.holds}"
    )

    print("\n  merging pieces into the sentencepiece model")
    merge_result = merge.merge_pieces(
        pretrained.NLLB_DIR / "sentencepiece.bpe.model",
        words,
        args.merged,
        name="nllb + authorized words",
    )
    print(
        f"  merged: pieces {merge_result.pieces_before}->{merge_result.pieces_after} "
        f"appended={merge_result.appended} "
        f"already_present={merge_result.already_present} "
        f"original_pieces_unmoved={merge_result.original_pieces_unmoved} "
        f"model_type={merge_result.describe()['model_type_name']}"
    )

    codes = [t for t in nllb.extra_special_tokens if pretrained.has_language(nllb, t)]
    relocated_tokens = ["<mask>", *codes]
    relocation = merge.plan_relocation(
        relocated_tokens,
        [pretrained.token_id(nllb, t) for t in relocated_tokens],
        pieces_before=merge_result.pieces_before,
        pieces_after=merge_result.pieces_after,
        vocabulary_size_before=nllb_diagnostic.length,
    )
    print(
        f"  relocation: {len(relocation.tokens)} tokens shift by {relocation.shift}; "
        f"amh_Ethi {pretrained.token_id(nllb, 'amh_Ethi')} -> "
        f"{pretrained.token_id(nllb, 'amh_Ethi') + relocation.shift}"
    )

    print("\nphase I: embedding resize and initialization on a tiny model")
    tiny = pe.tiny_model(vocabulary_size=256, model_dimension=16)
    resize = extension.resize_embeddings(tiny, 256 + 8)
    print(
        f"  resize: vocabulary {resize.vocabulary_before}->{resize.vocabulary_after} "
        f"rows_added={resize.rows_added} "
        f"tied {resize.embeddings_tied_before}->{resize.embeddings_tied_after} "
        f"output_resized={resize.output_projection_resized} "
        f"pretrained_rows_identical={resize.pretrained_rows_bit_identical} "
        f"params_added={resize.parameters_added} sound={resize.sound}"
    )

    new_rows = list(range(256, 256 + 8))
    initialization = extension.initialize_from_subwords(
        tiny, new_rows, {256 + i: [i, i + 1, i + 2] for i in range(8)}
    )
    print(
        f"  initialization ({initialization.strategy}): rows={initialization.rows} "
        f"distance_to_vocabulary_mean="
        f"{initialization.distance_to_vocabulary_mean:.4f} "
        f"distance_to_reference_mean="
        f"{initialization.distance_to_reference_mean:.4f} "
        f"rows_distinct={initialization.rows_are_distinct}"
    )

    print("\nphase J: can the new embedding rows receive gradients?")
    vocabulary = 256
    first_new_row = 248
    rows = torch.tensor([[first_new_row, first_new_row + 1, first_new_row + 2, 2]])
    verdicts = [
        pe.verify_lora_only(lambda: pe.tiny_model(vocabulary), first_new_row, rows, rows),
        pe.verify_lora_with_modules_to_save(
            lambda: pe.tiny_model(vocabulary), first_new_row, rows, rows
        ),
        pe.verify_lora_with_masked_embedding(
            lambda: pe.tiny_model(vocabulary), first_new_row, rows, rows
        ),
    ]
    for verdict in verdicts:
        # None, not 0.0, when the embedding never received a gradient at all:
        # the distinction between "trained to zero" and "not trained" is the
        # whole finding for the attention-only strategy.
        new_grad = (
            "none"
            if verdict.new_rows_gradient_norm is None
            else f"{verdict.new_rows_gradient_norm:.4f}"
        )
        old_grad = (
            "none"
            if verdict.pretrained_rows_gradient_norm is None
            else f"{verdict.pretrained_rows_gradient_norm:.4f}"
        )
        print(
            f"  {verdict.strategy:32} usable={verdict.usable!s:5} "
            f"one_tensor={verdict.input_output_embeddings_are_one_tensor!s:5} "
            f"tensors={verdict.distinct_embedding_tensors} "
            f"new_grad={new_grad:>8} "
            f"old_grad={old_grad:>8} "
            f"pretrained_identical="
            f"{verdict.pretrained_rows_bit_identical_after_step!s:5} "
            f"trainable={verdict.trainable_parameters}"
        )

    trainer = pe.exercise_trainer(vocabulary, first_new_row)
    print(
        f"\n  Seq2SeqTrainer: steps={trainer.steps_run} "
        f"loss_recorded={trainer.training_loss_recorded} "
        f"new_rows_changed={trainer.new_rows_changed} "
        f"pretrained_rows_identical={trainer.pretrained_rows_bit_identical} "
        f"still_tied={trainer.embeddings_still_tied} "
        f"adapter_saved={trainer.adapter_saved} reload={trainer.reload_matches} "
        f"integrates={trainer.integrates}"
    )

    payload = {
        "generated_at": generated_at,
        "no_pretrained_weights_downloaded": (
            "Every model in this file is a tiny config instantiated from scratch. "
            "The tokenizer artifacts are read from disk and were already pinned "
            "in Round 02."
        ),
        "what_a_pass_here_means": (
            "Shapes, ids, masks and gradients line up. It does not mean the "
            "model translates, and no tiny-model result in this file supports a "
            "claim about mBART-50's or NLLB-200's translation capability."
        ),
        "transformers_version_probed": pe.transformers_version(),
        "phase_h_language_conditioning": phase_h,
        "phase_i_vocabulary_extension": {
            "add_tokens": added_audit.describe(),
            "mbart_language_codes": mbart_audit.describe(),
            "sentencepiece_merge": merge_result.describe(),
            "relocation_the_merge_forces": relocation.describe(),
            "embedding_resize": resize.describe(),
            "initialization_from_subwords": initialization.describe(),
        },
        "phase_j_gradient_flow": {
            "strategies": [v.describe() for v in verdicts],
            "trainer_integration": trainer.describe(),
            "conclusion": next(
                (v.strategy for v in verdicts if v.usable),
                "no strategy measured as usable",
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
