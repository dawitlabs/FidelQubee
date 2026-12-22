"""Collect local pipeline outputs in the project layout without moving the originals."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect(root: Path) -> None:
    destinations = {
        "data/processed": "data/clean",
        "artifacts/corpus": "data/stats/local",
        "artifacts/round04/tokenizers": "models/tokenizer/local",
        "artifacts/round05/predictions": "results/local/predictions",
        "artifacts/round05/baseline-scores.json": "results/local/baseline-scores.json",
        "artifacts/round06/comparison.json": "results/local/comparison.json",
    }
    for adapter in sorted((root / "experiments").glob("*/adapter")):
        destinations[str(adapter.relative_to(root))] = (
            f"models/nllb-200-distilled-600M/{adapter.parent.name}/adapter"
        )

    for source, target in destinations.items():
        path = root / source
        if not path.exists():
            continue
        items = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in items:
            if not item.is_file() or item.is_symlink():
                continue
            output = root / target
            if item != path:
                output /= item.relative_to(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                print(f"Kept existing {output.relative_to(root)}")
                continue
            with item.open("rb") as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Copied {output.relative_to(root)}")


if __name__ == "__main__":
    collect(ROOT)
