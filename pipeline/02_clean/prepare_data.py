"""Normalize, filter, deduplicate and split sentence pairs using scripts/build_corpus.py."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "scripts/build_corpus.py"), run_name="__main__")
