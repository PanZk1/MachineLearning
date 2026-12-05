"""Validation pilot for V4 iterative-shortlist counterfactual reranking."""
from __future__ import annotations

import importlib.util
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "scripts/37_structural_counterfactual_pilot.py"


def main():
    spec = importlib.util.spec_from_file_location("v4_counterfactual", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE}")
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    pilot.RANKER_KIND = "cpiri_uncertainty_v4"
    pilot.ITERATIVE_SHORTLIST = True
    pilot.UNCERTAINTY_PENALTY = 1.0
    pilot.STRATEGY = "distance_matched"
    pilot.SEED = 6201
    pilot.GAMMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
    pilot.REMOVE_BUDGETS = (80, 120, 160)
    pilot.ADD_BUDGETS = (80, 120, 160)
    pilot.RUN = BASE / "results/65_v4_counterfactual_pilot"
    pilot.main()


if __name__ == "__main__":
    main()
