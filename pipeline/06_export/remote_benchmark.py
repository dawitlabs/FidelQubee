#!/usr/bin/env python3
"""Self-contained full-benchmark run for a remote GPU host (Kaggle or Colab).

**Why this file duplicates logic.** A remote notebook host has no copy of this
repository, so a script that imports `fidelqubee` cannot run there. Everything
needed is inlined, and the parts that matter are inlined *identically*: the
language-id table, the direction pair, the per-batch tensor check on the source
language, and identifier-keyed prediction records. A remote run that quietly
dropped the language check would be the one run nobody could audit.

**No GPU has been verified.** This project has no confirmed access to a free GPU
at the time of writing. This script is prepared infrastructure and its presence
is not a claim that it has been executed; the round report records the blocker.
It runs correctly on CPU too, slowly, which is how it was tested.

Upload this file plus `flores200.jsonl`, then:

    python remote_benchmark.py --benchmark flores200.jsonl --split devtest \\
        --direction amh_Ethi->gaz_Latn --out predictions.jsonl

It downloads the pinned checkpoint from the Hub, verifies the weight file's
sha256 against the digest recorded below, and writes one JSON object per line
keyed on the benchmark's own pair identifiers. Bring that file back and score it
with `pipeline/07_app/fq.py score`, which will refuse it if any identifier is missing or
foreign.

Resumable: re-running with the same `--out` skips identifiers already present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Type-only: the runtime imports are deferred into the functions that need
    # them so --help works on a host with nothing installed yet.
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

REPO_ID = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
WEIGHTS_SHA256 = "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42"

AMHARIC = "amh_Ethi"
GAZ = "gaz_Latn"
PUBLISHED_LANGUAGE_IDS = {AMHARIC: 256_009, GAZ: 256_135, "eng_Latn": 256_047, "<mask>": 256_203}
"""Identical to `fidelqubee.tokenization.pretrained.PUBLISHED_LANGUAGE_IDS`.

Inlined rather than imported, and checked rather than trusted: a remote host
resolving different ids would silently condition on the wrong languages, which
is the exact defect this project corrected in Round 05."""

DIRECTIONS = {f"{AMHARIC}->{GAZ}": (AMHARIC, GAZ), f"{GAZ}->{AMHARIC}": (GAZ, AMHARIC)}
MAX_INPUT_TOKENS = 512
EXPECTED_TOKENIZER_LENGTH = 256_204


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _official_split(record: dict[str, object]) -> str:
    """The official FLORES-200 split, derived exactly as the local reader does.

    `record["split"]` is the project's train/validation/test assignment and
    reads `test` for every benchmark row, so keying on it would collapse 997 dev
    and 1,012 devtest sentences into one set.

    The `source_record_id` fallback mirrors `fidelqubee.evaluation.runner`
    deliberately. On the current benchmark all 2,009 rows carry a `doc_id`
    suffix so it never fires, but two copies of this rule that diverge would
    make a remote run silently score a different set of sentences from a local
    one, and the identifiers would still match.
    """
    doc = str(record.get("doc_id", ""))
    _, _, suffix = doc.partition(":")
    if suffix:
        return suffix
    return str(record.get("source_record_id", "")).partition(":")[0] or "unknown"


def load_examples(path: Path, split: str, source_language: str) -> list[dict[str, str]]:
    """Read one official split, in deterministic identifier order.

    The official split comes from `doc_id`, not from the record's `split` field,
    which reads `test` for every reserved benchmark row and would collapse dev
    and devtest into one set.
    """
    amharic_source = source_language == AMHARIC
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if _official_split(record) != split:
            continue
        rows.append(
            {
                "example_id": f"{record['pair_id']}:{source_language}->"
                f"{GAZ if amharic_source else AMHARIC}",
                "source": record["raw_am"] if amharic_source else record["raw_om"],
            }
        )
    if not rows:
        raise SystemExit(f"{path}: no rows with official split {split!r}")
    rows.sort(key=lambda row: row["example_id"])
    return rows


def _single_id(tokenizer: PreTrainedTokenizerBase, token: str) -> int:
    """``convert_tokens_to_ids`` is typed as returning an int or a list of them."""
    value = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(value, int):
        raise SystemExit(f"{token!r} resolved to {value!r}, which is not a single id")
    return value


def acquire() -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, int], str]:
    """Download, verify, and load. Returns the model, tokenizer, ids and device.

    The heavy imports live here rather than at module scope so that
    ``--help`` works on a bare host before any dependency is installed, which is
    the first thing anyone does with an unfamiliar script.
    """
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: PLC0415

    print(f"downloading {REPO_ID} at {REVISION}", flush=True)
    snapshot = Path(snapshot_download(REPO_ID, revision=REVISION))
    weights = snapshot / "pytorch_model.bin"
    print("verifying the weight file", flush=True)
    measured = sha256_of(weights)
    if measured != WEIGHTS_SHA256:
        raise SystemExit(f"{weights}: sha256 {measured}, expected {WEIGHTS_SHA256}")
    print("  sha256 matches", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    if len(tokenizer) != EXPECTED_TOKENIZER_LENGTH:
        raise SystemExit(
            f"tokenizer reports len={len(tokenizer)}, expected {EXPECTED_TOKENIZER_LENGTH}"
        )
    found = {token: _single_id(tokenizer, token) for token in PUBLISHED_LANGUAGE_IDS}
    if found != PUBLISHED_LANGUAGE_IDS:
        raise SystemExit(
            f"language ids differ from the published checkpoint: {found} against "
            f"{PUBLISHED_LANGUAGE_IDS}. Conditioning on these would use the wrong "
            "languages and every other property would still look correct."
        )
    print(f"  language ids verified: {found}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"loading the model on {device} as {dtype}", flush=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(snapshot), dtype=dtype).to(device)
    model.eval()
    return model, tokenizer, found, device


def resume_from(path: Path) -> dict[str, dict[str, object]]:
    """Predictions already written, dropping a truncated final line."""
    if not path.exists():
        return {}
    found: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        found[str(record["example_id"])] = record
    return found


def write_atomically(path: Path, records: list[dict[str, object]]) -> None:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)


def translate_all(
    loaded: tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, int], str],
    examples: list[dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    """Translate the pending examples, checkpointing after every batch."""
    import torch  # noqa: PLC0415

    model, tokenizer, ids, device = loaded
    source_language, target_language = DIRECTIONS[args.direction]
    expected_source_id, forced = ids[source_language], ids[target_language]

    done = resume_from(args.out)
    pending = [e for e in examples if e["example_id"] not in done]
    print(f"{len(pending)} to translate, {len(done)} already done", flush=True)

    records = list(done.values())
    start = time.perf_counter()
    with torch.inference_mode():
        for index in range(0, len(pending), args.batch_size):
            batch = pending[index : index + args.batch_size]
            tokenizer.src_lang = source_language
            tokenizer.tgt_lang = target_language
            encoded = tokenizer(
                [e["source"] for e in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
            ).to(device)

            first = {int(row[0]) for row in encoded["input_ids"]}
            if first != {expected_source_id}:
                raise SystemExit(
                    f"encoding for {args.direction} should begin with "
                    f"{expected_source_id} on every row, found {sorted(first)}. The "
                    "tokenizer's language state did not take effect."
                )

            generated = model.generate(  # type: ignore[operator]
                **encoded,
                forced_bos_token_id=forced,
                num_beams=args.beams,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                early_stopping=args.beams > 1,
            )
            for example, output in zip(
                batch, tokenizer.batch_decode(generated, skip_special_tokens=True), strict=True
            ):
                records.append(
                    {
                        "example_id": example["example_id"],
                        "direction": args.direction,
                        "output": output,
                        "model_revision": REVISION,
                        "official_split": args.split,
                        "num_beams": args.beams,
                        "max_new_tokens": args.max_new_tokens,
                        "device": device,
                    }
                )
            write_atomically(args.out, records)
            elapsed = time.perf_counter() - start
            print(
                f"  {len(records)}/{len(examples)} in {elapsed:.0f}s "
                f"({len(records) / max(elapsed, 1e-9):.2f} sentences/s)",
                flush=True,
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument("--direction", default=f"{AMHARIC}->{GAZ}", choices=sorted(DIRECTIONS))
    parser.add_argument("--out", type=Path, default=Path("predictions.jsonl"))
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    source_language, _ = DIRECTIONS[args.direction]
    loaded = acquire()

    examples = load_examples(args.benchmark, args.split, source_language)
    if args.limit:
        examples = examples[: args.limit]

    records = translate_all(loaded, examples, args)
    complete = len(records) == len(examples)
    print(f"\n{len(records)}/{len(examples)} -> {args.out}")
    print("complete" if complete else "PARTIAL: re-run with the same --out to continue")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
