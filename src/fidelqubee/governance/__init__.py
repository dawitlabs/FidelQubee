"""Data governance: what each source actually permits, and what it does not.

Separate from :mod:`fidelqubee.collection.sources`, which records *where* a
source is. This package records *whether we may use it*, for which purpose, on
whose authority, and what evidence says so.
"""

from fidelqubee.governance.licensing import (
    DecisionStatus,
    LicenceEvidence,
    Permission,
    RightsDecision,
    RightsError,
    RightsRecord,
    SourceRights,
    UsageRight,
    assert_training_rights,
    inventory,
    parse_decisions,
    resolve,
)

__all__ = [
    "DecisionStatus",
    "LicenceEvidence",
    "Permission",
    "RightsDecision",
    "RightsError",
    "RightsRecord",
    "SourceRights",
    "UsageRight",
    "assert_training_rights",
    "inventory",
    "parse_decisions",
    "resolve",
]
