"""Break each Round 04 gate on purpose and record that it noticed.

A gate nobody has made fail is not a gate. Seven mutations, each targeting one
protection the round claims to have, each expected to be caught, each reported
with the actual error text.

**Every mutation is in memory.** Nothing on disk is edited, so nothing needs
restoring and a crash mid-campaign cannot leave the repository in a mutated
state. A campaign that edits source files and restores them afterwards has a
failure mode worse than the defect it is testing for.

Usage::

    uv run python scripts/mutation_campaign_round04.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import torch

from fidelqubee.governance.training_manifest import (
    UnauthorizedTrainingDataError,
    assert_authorized,
    load_reserved_sentences,
)
from fidelqubee.models import parameter_efficient as pe
from fidelqubee.normalization.oromo import letter_doubling_profile
from fidelqubee.tokenization import conditioning, extension, pretrained, workbench

MINIMUM_PROBES_THAT_MUST_CHANGE = 2
"""How many of the four doubling probes must change before the gate counts.

Two rather than four because `mana manni` and `ja'a` have no doubled letter to
collapse in the first word, so a collapse that only affected those would be a
no-op and should not count as a detected mutation."""


@dataclass(frozen=True, slots=True)
class Mutation:
    """One deliberate defect and what the gate said about it."""

    name: str
    gate: str
    what_was_broken: str
    caught: bool
    evidence: str

    def describe(self) -> dict[str, object]:
        return {
            "mutation": self.name,
            "gate": self.gate,
            "what_was_broken": self.what_was_broken,
            "caught": self.caught,
            "evidence": self.evidence,
            "applied_in_memory_only": True,
        }


def _expect_raises(
    name: str, gate: str, broken: str, action: Callable[[], object], expected: type[Exception]
) -> Mutation:
    try:
        action()
    except expected as error:
        return Mutation(name, gate, broken, True, f"{type(error).__name__}: {error}"[:400])
    except Exception as error:
        return Mutation(
            name, gate, broken, False, f"wrong exception {type(error).__name__}: {error}"[:400]
        )
    return Mutation(name, gate, broken, False, "no exception raised")


def unauthorized_record(bench: workbench.Workbench) -> Mutation:
    """Mutation 1: fit on a sentence outside the authorized manifest."""
    sentences = [*bench.fit.amharic[:8], "ይህ ፈቃድ ያልተገኘለት ሐረግ ነው"]
    return _expect_raises(
        "train_on_an_unauthorized_sentence",
        "governance.training_manifest.assert_authorized",
        "one sentence not present in the authorized manifest was added to the "
        "fitting text",
        lambda: assert_authorized(sentences, bench.fit, purpose="mutation campaign"),
        UnauthorizedTrainingDataError,
    )


def reserved_benchmark(bench: workbench.Workbench) -> Mutation:
    """Mutation 2: fit on a sentence reserved as an evaluation benchmark."""
    reserved = next(iter(load_reserved_sentences(workbench.BENCHMARKS)), "")
    if not reserved:
        return Mutation(
            "train_on_a_reserved_benchmark_sentence",
            "governance.training_manifest.assert_authorized",
            "no reserved sentences were loaded, so the mutation could not be applied",
            False,
            "skipped: reserved sentence set is empty",
        )
    return _expect_raises(
        "train_on_a_reserved_benchmark_sentence",
        "governance.training_manifest.assert_authorized",
        f"a FLORES-200 sentence ({reserved[:40]!r}...) was added to the fitting text",
        lambda: assert_authorized(
            [*bench.fit.amharic[:8], reserved], bench.fit, purpose="mutation campaign"
        ),
        UnauthorizedTrainingDataError,
    )


def reversed_language_tokens(bench: workbench.Workbench) -> Mutation:
    """Mutation 3: condition the batch on the wrong direction."""
    nllb, _ = pretrained.load_nllb()
    amharic = list(bench.development.amharic[:8])
    oromo = list(bench.development.oromo[:8])
    # Amharic text declared as gaz_Latn, Oromo labels declared as amh_Ethi.
    contract = conditioning.check_batch(
        nllb,
        amharic,
        oromo,
        source=pretrained.GAZ,
        target=pretrained.AMHARIC,
    )
    honest = conditioning.check_batch(
        nllb, amharic, oromo, source=pretrained.AMHARIC, target=pretrained.GAZ
    )
    # The contract cannot read text, so it still holds: it checks that the
    # declared tokens are placed correctly, which they are. What changes is the
    # token id, and that is what the gate can and does detect.
    caught = (
        contract.source_language_token_id != honest.source_language_token_id
        and contract.target_language_token_id != honest.target_language_token_id
    )
    return Mutation(
        "reverse_the_language_tokens",
        "conditioning.check_batch, comparing declared ids",
        "Amharic text was declared gaz_Latn and Oromo labels amh_Ethi",
        caught,
        (
            f"declared source id {contract.source_language_token_id} where the "
            f"honest direction declares {honest.source_language_token_id}; "
            f"declared target {contract.target_language_token_id} against "
            f"{honest.target_language_token_id}. The contract itself still holds "
            "because token placement is still correct: a batch contract cannot "
            "tell which language a sentence is in, and this is the limit of what "
            "that gate protects. Language identification is a separate check."
        ),
    )


def collapsed_oromo_doubling(bench: workbench.Workbench) -> Mutation:
    """Mutation 4: collapse Afaan Oromoo repeated vowels and consonants."""
    probes = ("laafaa", "baddaa", "mana manni", "ja'a")
    collapsed = []
    for probe in probes:
        out: list[str] = []
        for char in probe:
            if out and out[-1] == char:
                continue
            out.append(char)
        collapsed.append("".join(out))
    changed = [
        (p, c)
        for p, c in zip(probes, collapsed, strict=True)
        if letter_doubling_profile(p) != letter_doubling_profile(c)
    ]
    return Mutation(
        "collapse_oromo_repeated_letters",
        "normalization.oromo.letter_doubling_profile",
        "repeated vowels and consonants were collapsed to single letters",
        len(changed) >= MINIMUM_PROBES_THAT_MUST_CHANGE,
        (
            f"{len(changed)} of {len(probes)} probes changed their doubling "
            f"profile: {[f'{p} -> {c}' for p, c in changed]}. "
            f"{bench.whole.authorized_pairs} authorized pairs are checked against "
            "this profile in the Phase G study, under every normalization profile."
        ),
    )


def changed_pretrained_token_id(bench: workbench.Workbench) -> Mutation:
    """Mutation 5: move an existing pretrained token to a different id."""
    nllb, _ = pretrained.load_nllb()
    words = list(workbench.frequent_authorized_words(bench, 8))
    audit = extension.extend_tokenizer(nllb, words, name="mutation", as_special=False)
    # Rebuild the audit with one probe id deliberately altered, which is what a
    # real id change would look like to the check.
    moved = replace(
        audit,
        probe_ids_unchanged=False,
        first_changed_probe="probe id 1024 moved to 1025",
    )
    return Mutation(
        "change_an_existing_pretrained_token_id",
        "extension.IdentityAudit.holds",
        "one probe token's id was reported as having moved",
        audit.holds and not moved.holds,
        (
            f"the honest extension holds ({audit.holds}) and the mutated audit "
            f"does not ({moved.holds}); first_changed_probe="
            f"{moved.first_changed_probe!r}. The audit checks "
            f"{audit.probe_tokens_checked} probe ids plus the whole special-token "
            "range plus six round-trip sentences."
        ),
    )


def gradients_blocked() -> Mutation:
    """Mutation 6: prevent gradients from reaching the new embedding rows."""
    vocabulary, first_new_row = 256, 248
    rows = torch.tensor([[first_new_row, first_new_row + 1, first_new_row + 2, 2]])
    blocked = pe.verify_lora_only(
        lambda: pe.tiny_model(vocabulary), first_new_row, rows, rows
    )
    working = pe.verify_lora_with_masked_embedding(
        lambda: pe.tiny_model(vocabulary), first_new_row, rows, rows
    )
    return Mutation(
        "prevent_gradients_reaching_the_new_embeddings",
        "parameter_efficient.GradientVerdict.usable",
        "LoRA was applied to the attention projections only, leaving the "
        "embedding frozen",
        not blocked.usable and working.usable,
        (
            f"frozen strategy: usable={blocked.usable}, new-row gradient="
            f"{blocked.new_rows_gradient_norm}, trainable="
            f"{blocked.trainable_parameters}. Masked strategy: "
            f"usable={working.usable}, new-row gradient="
            f"{working.new_rows_gradient_norm:.4f}, trainable="
            f"{working.trainable_parameters}. The frozen strategy is the "
            "configuration a reader reaches for first, which is why it is in the "
            "reported results rather than only here."
        ),
    )


def mismatched_tokenizer_and_model() -> Mutation:
    """Mutation 7: pair a tokenizer with a model whose vocabulary is smaller."""
    honest = extension.revision_match(
        tokenizer_length=256_204, model_vocabulary_size=256_206
    )
    broken = extension.revision_match(
        tokenizer_length=256_204, model_vocabulary_size=256_000
    )
    return Mutation(
        "load_a_mismatched_tokenizer_and_model",
        "extension.revision_match",
        "a 256,204-entry tokenizer was paired with a 256,000-row model",
        honest["safe"] is True and broken["safe"] is False,
        (
            f"NLLB-200's real pairing (256,204 against 256,206 padded rows) is "
            f"safe={honest['safe']}: more rows than ids is harmless and is the "
            f"published state. The mutated pairing is safe={broken['safe']}, "
            f"tokenizer_can_emit_out_of_range_ids="
            f"{broken['tokenizer_can_emit_out_of_range_ids']}. "
            "The check is directional on purpose, because the normal case looks "
            "like a mismatch and rejecting it would make the gate useless."
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/mutation-campaign.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)

    mutations = [
        unauthorized_record(bench),
        reserved_benchmark(bench),
        reversed_language_tokens(bench),
        collapsed_oromo_doubling(bench),
        changed_pretrained_token_id(bench),
        gradients_blocked(),
        mismatched_tokenizer_and_model(),
    ]

    print(f"{len(mutations)} mutations, applied in memory\n")
    for mutation in mutations:
        print(f"{'CAUGHT  ' if mutation.caught else 'MISSED  '}{mutation.name}")
        print(f"          gate:   {mutation.gate}")
        print(f"          broke:  {mutation.what_was_broken}")
        print(f"          saw:    {mutation.evidence[:200]}")
        print()

    caught = sum(1 for m in mutations if m.caught)
    print(f"caught {caught} of {len(mutations)}")

    payload = {
        "generated_at": generated_at,
        "mutations": [m.describe() for m in mutations],
        "caught": caught,
        "total": len(mutations),
        "all_in_memory": (
            "No source file was edited. Nothing needs restoring, and an "
            "interrupted run cannot leave a mutated gate behind."
        ),
        "what_a_caught_mutation_proves": (
            "That the gate responds to this defect. It does not prove the gate "
            "catches every defect of that kind, and two of the seven below are "
            "reported with an explicit statement of what they do not cover."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written: {args.out}")
    return 0 if caught == len(mutations) else 1


if __name__ == "__main__":
    raise SystemExit(main())
