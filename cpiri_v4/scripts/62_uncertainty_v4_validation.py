"""Validation-only audit of uncertainty-aware ensemble graph repair."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE
SOURCE = ROOT / "resources/attention"
GRAPH_RUN = ROOT / "resources/protocol"
RUN = BASE / "results/62_uncertainty_v4_validation"
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0)
sys.path.insert(0, str(ROOT))

from graph_repair.baselines import build_cases  # noqa: E402
from graph_repair.data import load_data  # noqa: E402
from graph_repair.graphs import candidate_labels, off_diagonal  # noqa: E402
from graph_repair.metrics import ranking_metrics  # noqa: E402
from graph_repair.scores import geographic_distances  # noqa: E402
from graph_repair.structural_repair import (  # noqa: E402
    fit_cpiri_structural_ranker_ensemble,
    iterative_repair,
)


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    data = load_data(ROOT)
    distance = geographic_distances(data.coordinates)
    cfg = json.loads((GRAPH_RUN / "config.json").read_text())
    with np.load(SOURCE / "selected_relationship_scores.npz") as arrays:
        scores = {name: arrays[name] for name in arrays.files}
    fit = build_cases(data.adjacency, distance, cfg, "fit")
    validation = [case for case in build_cases(data.adjacency, distance, cfg, "validation")
                  if case.metadata["strategy"] == "distance_matched"]
    ranker, settings = fit_cpiri_structural_ranker_ensemble(scores, fit, ensemble_size=5)
    clean = data.adjacency > 0
    eligible = off_diagonal(len(clean))
    ranking_rows, repair_rows = [], []
    for beta in BETAS:
        ranker.uncertainty_penalty = beta
        for case in validation:
            matrix = ranker(case.adjacency)
            for task in ("missing", "spurious"):
                pool, labels = candidate_labels(case, task)
                values = matrix[pool] if task == "missing" else -matrix[pool]
                ranking_rows.append({"beta": beta, "task": task, **case.metadata,
                                     **ranking_metrics(labels, values, 100)})
            fixed, edits = iterative_repair(case.adjacency, ranker, 120, 120, 10)
            before = int(np.count_nonzero(((case.adjacency > 0) != clean) & eligible))
            after = int(np.count_nonzero(((fixed > 0) != clean) & eligible))
            repair_rows.append({"beta": beta, **case.metadata, "edits": len(edits),
                                "precision": (before + len(edits) - after) / (2 * len(edits)),
                                "errors_after": after,
                                "net_errors_corrected": before - after})
        print("beta", beta, "complete", flush=True)
    ranking = pd.DataFrame(ranking_rows)
    ranking.to_csv(RUN / "ranking_metrics.csv", index=False)
    ranking_summary = (ranking.groupby(["beta", "task"], as_index=False)
                       .agg(auprc=("auprc_ap", "mean"),
                            precision_at_100=("precision_at_k", "mean")))
    ranking_summary.to_csv(RUN / "ranking_summary.csv", index=False)
    repairs = pd.DataFrame(repair_rows)
    repairs.to_csv(RUN / "repair_metrics.csv", index=False)
    repair_summary = (repairs.groupby("beta", as_index=False)
                      .agg(graphs=("seed", "nunique"), precision=("precision", "mean"),
                           errors_after=("errors_after", "mean"),
                           net_errors_corrected=("net_errors_corrected", "mean"))
                      .sort_values(["errors_after", "precision"], ascending=[True, False]))
    repair_summary.to_csv(RUN / "repair_summary.csv", index=False)
    selected_beta = float(repair_summary.iloc[0].beta)
    (RUN / "selection.json").write_text(json.dumps({
        "scope": "validation-only uncertainty selection", "test_accessed": False,
        "fit_seeds": cfg["fit_seeds"], "validation_seeds": cfg["validation_seeds"],
        "ranker": settings, "beta_grid": BETAS, "selected_beta": selected_beta,
        "repair": {"remove": 120, "add": 120, "batch_size": 10},
    }, indent=2))
    print(ranking_summary.to_string(index=False), flush=True)
    print("\n", repair_summary.to_string(index=False), flush=True)
    print("SELECTED_BETA=", selected_beta, flush=True)
    print("COMPLETE=", RUN, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
