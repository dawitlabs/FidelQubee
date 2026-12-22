"""Audit each source's usage rights separately and gate the corpus on them.

Resolves every source's rights stack, cross-checks it against the datasets the
corpus actually contains, and reports which datasets are in use without a
permission or an approved decision. Exits non-zero when any are, because an
unresolved rights question is a blocker and should read as one.

Public accessibility is never treated as a permission: an aggregator such as
OPUS grants no rights of its own, so the underlying corpus's terms decide.

Usage::

    uv run python scripts/research/audit_licensing.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import Split, read_jsonl
from fidelqubee.governance import licensing
from fidelqubee.governance.licensing import DecisionStatus, UsageRight
from fidelqubee.governance.registry import MODEL_RIGHTS, REGISTRY


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument(
        "--decisions", type=Path, default=Path("data/configs/rights-decisions.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round03/licensing-inventory.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    decisions = licensing.parse_decisions(json.loads(args.decisions.read_text(encoding="utf-8")))
    records = list(read_jsonl(args.corpus))
    usable = [r for r in records if r.split in (Split.TRAIN, Split.VALIDATION, Split.TEST)]
    datasets_in_use = sorted({r.dataset for r in usable})

    print("resolved rights per source")
    for key in sorted(REGISTRY):
        source = REGISTRY[key]
        research = source.resolved[UsageRight.ACADEMIC_RESEARCH]
        print(
            f"  {key:22} research={research.value:11} "
            f"bound_by={source.binding_party(UsageRight.ACADEMIC_RESEARCH)[:44]:44} "
            f"quarantined={source.quarantined}"
        )

    print("\nright-by-right matrix")
    header = "  " + "dataset".ljust(22) + "".join(r.value[:13].ljust(14) for r in UsageRight)
    print(header)
    for key in sorted(REGISTRY):
        row = "".join(REGISTRY[key].resolved[r].value[:13].ljust(14) for r in UsageRight)
        print(f"  {key:22}{row}")

    print("\nmodel licences")
    for name, record in sorted(MODEL_RIGHTS.items()):
        print(
            f"  {name:28} {record.licence_label:16} "
            f"commercial={record.permission(UsageRight.COMMERCIAL_USE).value}"
        )

    print(f"\ndatasets present in a usable split: {datasets_in_use}")
    gate_error = ""
    try:
        licensing.assert_training_rights(datasets_in_use, REGISTRY, decisions)
        print("  governance gate: PASS")
    except licensing.RightsError as error:
        gate_error = str(error)
        print(f"  governance gate: BLOCKED\n    {gate_error}")

    pending = [d for d in decisions if d.status is DecisionStatus.PENDING]
    print(f"\npending owner decisions: {len(pending)}")
    for decision in pending:
        print(f"  {decision.dataset_id}/{decision.right.value}")

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "inventory": licensing.inventory(REGISTRY),
        "model_rights": {k: v.describe() for k, v in sorted(MODEL_RIGHTS.items())},
        "datasets_in_usable_splits": datasets_in_use,
        "records_in_usable_splits": len(usable),
        "governance_gate": {
            "passed": not gate_error,
            "error": gate_error,
        },
        "decisions": [d.describe() for d in decisions],
        "pending_decisions": [d.describe() for d in pending],
        "aggregator_note": (
            "Availability through an aggregator is never a permission. OPUS "
            "repackaging grants no rights, so each OPUS corpus resolves against "
            "its underlying rights holder."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 1 if gate_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
