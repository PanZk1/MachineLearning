"""Confirm V4 iterative-shortlist counterfactual settings on validation graphs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "scripts/37_structural_counterfactual_pilot.py"
RUN = BASE / "results/66_v4_counterfactual_validation"


def load_pilot():
    spec = importlib.util.spec_from_file_location("v4_counterfactual", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    pilot = load_pilot()
    pilot.RANKER_KIND = "cpiri_uncertainty_v4"
    pilot.ITERATIVE_SHORTLIST = True
    pilot.UNCERTAINTY_PENALTY = 1.0
    pilot.STRATEGY = "distance_matched"
    pilot.GAMMAS = (4.0,)
    pilot.REMOVE_BUDGETS = (160,)
    pilot.ADD_BUDGETS = (80,)
    rows = []
    for seed in range(6202, 6206):
        pilot.SEED = seed
        pilot.RUN = RUN / f"seed_{seed}"
        pilot.main()
        frame = pd.read_csv(pilot.RUN / "grid.csv")
        frame.insert(0, "seed", seed)
        rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(RUN / "confirmation.csv", index=False)
    paired = result.pivot(index="seed", columns="method", values="repaired_holdout_mae")
    paired["counterfactual_wins"] = (
        paired["structural_counterfactual"] < paired["structural_only"]
    )
    paired.to_csv(RUN / "paired.csv")
    print(result.groupby("method")[["precision", "net_errors_corrected",
                                      "repaired_holdout_mae", "gap_recovered"]]
          .mean().to_string(), flush=True)
    print("WINS", int(paired.counterfactual_wins.sum()), "/", len(paired), flush=True)
    print("COMPLETE=", RUN, flush=True)


if __name__ == "__main__":
    main()
