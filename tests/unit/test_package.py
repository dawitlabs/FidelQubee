"""Import smoke tests: the package and its public surface load on a clean CPU env."""

from __future__ import annotations

import importlib

import pytest

import fidelqubee
import fidelqubee.normalization as norm

IMPLEMENTED = [
    "fidelqubee",
    "fidelqubee.normalization",
    "fidelqubee.corpus",
    "fidelqubee.models",
    "fidelqubee.tokenization",
]
PLANNED = [
    "fidelqubee.training",
    "fidelqubee.evaluation",
    "fidelqubee.inference",
]


@pytest.mark.parametrize("module", IMPLEMENTED + PLANNED)
def test_every_subpackage_imports_without_heavy_dependencies(module: str) -> None:
    importlib.import_module(module)


def test_version_is_exposed() -> None:
    assert fidelqubee.__version__ == "0.1.0"


def test_public_normalization_surface() -> None:
    assert set(norm.__all__) <= set(dir(norm))


@pytest.mark.parametrize("module", PLANNED)
def test_planned_subpackages_expose_no_api_yet(module: str) -> None:
    """Guards against stubs that look implemented.

    ``fidelqubee.collection`` left this list in Round 02 when it was actually
    implemented, ``fidelqubee.models`` left it in Round 03 when the mBART-50
    adaptation checks were built, and ``fidelqubee.tokenization`` left it in
    Round 04. The rest stay here until the round that builds
    them.
    """
    mod = importlib.import_module(module)
    public = [n for n in vars(mod) if not n.startswith("_")]
    assert public == [], f"{module} unexpectedly exposes {public}"
