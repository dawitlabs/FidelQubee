"""Adapter artifacts, and the compatibility check PEFT does not perform.

``adapter_config.json`` records ``base_model_name_or_path`` as a string. PEFT
compares nothing: ``PeftModel.from_pretrained`` will happily attach a 600M
adapter's matrices to any model whose module names match, and NLLB-200's
distilled 600M and 1.3B checkpoints share every module name. The revision is not
recorded at all, so an adapter trained on one revision loads onto another
without a word.

The failure is silent and produces a *plausible* model: shapes line up or the
load raises deep in a state-dict copy, and when they do line up the result
translates, badly, for a reason nothing in the artifact can explain. So this
module writes a card beside the adapter carrying the base repository, the exact
revision and the weight digest, and :func:`load` refuses a base that does not
match it.

The card also carries what the adapter may be used for. The NLLB-200 checkpoint
is CC-BY-NC-4.0; anything derived from it inherits the non-commercial term, and
the training corpus carries its own attribution and share-alike obligations.
Those travel with the artifact rather than living only in a document.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from fidelqubee.inference.artifacts import LICENSE, LICENSE_NOTE, ModelArtifacts

CARD_FILE = "fidelqubee-adapter.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


class AdapterError(RuntimeError):
    """An adapter artifact is incomplete, or does not belong to this base model."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class AdapterCard:
    """Everything needed to say what an adapter is and what it may be used for.

    :param development_results: the scores selection was made on. Development
        only: a card never carries a final-test score, because an artifact that
        quotes its own test result invites the next run to be selected on it.
    :param benchmark_status: a sentence, not a number, for the same reason.
    """

    run_id: str
    base_model: str
    base_revision: str
    base_weight_sha256: str
    tokenizer_sha256: str
    adapter_sha256: str
    adapter_config: dict[str, object]
    training_manifest_hash: str
    training_examples_hash: str
    development_examples_hash: str
    experiment_config_hash: str
    seed: int
    checkpoint: str
    trainable_parameters: int
    total_parameters: int
    base_parameters_unchanged: bool
    license: str = LICENSE
    license_note: str = LICENSE_NOTE
    development_results: dict[str, object] = field(default_factory=dict)
    benchmark_status: str = "not evaluated"
    training_data_restrictions: tuple[str, ...] = ()
    known_limitations: tuple[str, ...] = ()

    def describe(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "base_model": self.base_model,
            "base_revision": self.base_revision,
            "base_weight_sha256": self.base_weight_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "adapter_sha256": self.adapter_sha256,
            "adapter_config": self.adapter_config,
            "training_manifest_hash": self.training_manifest_hash,
            "training_examples_hash": self.training_examples_hash,
            "development_examples_hash": self.development_examples_hash,
            "experiment_config_hash": self.experiment_config_hash,
            "seed": self.seed,
            "checkpoint": self.checkpoint,
            "trainable_parameters": self.trainable_parameters,
            "total_parameters": self.total_parameters,
            "trainable_percent": round(100 * self.trainable_parameters / self.total_parameters, 6),
            "base_parameters_unchanged": self.base_parameters_unchanged,
            "license": self.license,
            "license_note": self.license_note,
            "development_results": self.development_results,
            "benchmark_status": self.benchmark_status,
            "training_data_restrictions": list(self.training_data_restrictions),
            "known_limitations": list(self.known_limitations),
            "publication": (
                "Research artifact. Not published. Weights, adapters and derived datasets "
                "require explicit owner approval and a licence review before release."
            ),
        }

    def write(self, directory: Path) -> Path:
        path = directory / CARD_FILE
        path.write_text(
            json.dumps(self.describe(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def read(cls, directory: Path) -> AdapterCard:
        path = directory / CARD_FILE
        if not path.exists():
            raise AdapterError(
                f"{directory} has no {CARD_FILE}: the base checkpoint this adapter belongs to "
                "is unrecorded, so it cannot be loaded safely"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        for derived in ("trainable_percent", "publication"):
            payload.pop(derived, None)
        payload["training_data_restrictions"] = tuple(payload["training_data_restrictions"])
        payload["known_limitations"] = tuple(payload["known_limitations"])
        return cls(**payload)


def build_card(
    *,
    run_id: str,
    artifacts: ModelArtifacts,
    adapter_dir: Path,
    training_manifest_hash: str,
    training_examples_hash: str,
    development_examples_hash: str,
    experiment_config_hash: str,
    seed: int,
    checkpoint: str,
    trainable_parameters: int,
    total_parameters: int,
    base_parameters_unchanged: bool,
    development_results: dict[str, object],
    benchmark_status: str,
    training_data_restrictions: tuple[str, ...],
    known_limitations: tuple[str, ...],
) -> AdapterCard:
    """Read the digests off disk and assemble the card.

    :raises AdapterError: if the adapter directory is missing either file PEFT
        writes. A card describing an absent adapter is worse than no card.
    """
    for name in (ADAPTER_WEIGHTS, ADAPTER_CONFIG):
        if not (adapter_dir / name).exists():
            raise AdapterError(f"{adapter_dir} has no {name}")
    digests = {file.name: file.sha256 for file in artifacts.files}
    return AdapterCard(
        run_id=run_id,
        base_model=artifacts.repo_id,
        base_revision=artifacts.revision,
        base_weight_sha256=_digest_of(digests, "pytorch_model.bin"),
        tokenizer_sha256=_digest_of(digests, "tokenizer.json"),
        adapter_sha256=_sha256(adapter_dir / ADAPTER_WEIGHTS),
        adapter_config=json.loads((adapter_dir / ADAPTER_CONFIG).read_text(encoding="utf-8")),
        training_manifest_hash=training_manifest_hash,
        training_examples_hash=training_examples_hash,
        development_examples_hash=development_examples_hash,
        experiment_config_hash=experiment_config_hash,
        seed=seed,
        checkpoint=checkpoint,
        trainable_parameters=trainable_parameters,
        total_parameters=total_parameters,
        base_parameters_unchanged=base_parameters_unchanged,
        development_results=development_results,
        benchmark_status=benchmark_status,
        training_data_restrictions=training_data_restrictions,
        known_limitations=known_limitations,
    )


def _digest_of(digests: dict[str, str], name: str) -> str:
    """Read a digest ``resolve()`` already computed, rather than hashing again.

    ``ArtifactFile.sha256`` is measured during resolution and verified against
    the publisher there. Re-hashing a 2.46 GB weight file to fill in a card
    would cost twenty seconds and could only ever agree.
    """
    digest = digests.get(name)
    if digest is None:
        raise AdapterError(f"the resolved artifact set has no {name}")
    return digest


def assert_compatible(card: AdapterCard, artifacts: ModelArtifacts) -> None:
    """Refuse an adapter whose card names a different base checkpoint.

    Compares the revision *and* the weight digest. The revision alone would
    accept a locally modified snapshot that still answers to the right commit;
    the digest alone would accept a re-tagged identical file, which is harmless
    but leaves the mismatch unreported.

    :raises AdapterError: on any disagreement, naming both values.
    """
    problems: list[str] = []
    if card.base_model != artifacts.repo_id:
        problems.append(f"repository: card {card.base_model!r}, loaded {artifacts.repo_id!r}")
    if card.base_revision != artifacts.revision:
        problems.append(f"revision: card {card.base_revision}, loaded {artifacts.revision}")
    digests = {file.name: file.sha256 for file in artifacts.files}
    measured = digests.get("pytorch_model.bin")
    if measured is not None and card.base_weight_sha256 != measured:
        problems.append(f"weight sha256: card {card.base_weight_sha256}, measured {measured}")
    if problems:
        raise AdapterError(
            f"adapter {card.run_id!r} was trained against a different base checkpoint; "
            + "; ".join(problems)
        )
