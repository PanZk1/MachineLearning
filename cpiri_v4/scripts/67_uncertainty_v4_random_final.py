"""Fresh-seed confirmation of V4 under standard random corruption."""
from __future__ import annotations

import importlib.util
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "scripts/64_uncertainty_v4_final.py"


def main():
    spec = importlib.util.spec_from_file_location("v4_random_final", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE}")
    final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(final)
    final.STRATEGY = "random"
    final.TEST_SEEDS = tuple(range(7001, 7011))
    final.RUN = BASE / "results/67_uncertainty_v4_random_final"
    final.main()


if __name__ == "__main__":
    main()
