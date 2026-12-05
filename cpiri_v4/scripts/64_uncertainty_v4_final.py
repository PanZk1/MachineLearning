"""Fresh-seed final test of uncertainty-aware iterative CPiRi repair."""
from __future__ import annotations

import hashlib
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
RUN = BASE / "results/64_uncertainty_v4_final"
HORIZONS = (15, 30, 60)
TEST_SEEDS = tuple(range(6901, 6911))
STRATEGY = "distance_matched"
sys.path.insert(0, str(ROOT))

from graph_repair.baselines import build_cases  # noqa: E402
from graph_repair.data import load_data  # noqa: E402
from graph_repair.dcrnn import AcceleratedDCRNN, official_windows  # noqa: E402
from graph_repair.graphs import corrupt, off_diagonal  # noqa: E402
from graph_repair.metrics import forecast_metrics  # noqa: E402
from graph_repair.scores import geographic_distances  # noqa: E402
from graph_repair.structural_repair import (  # noqa: E402
    fit_cpiri_structural_ranker_ensemble,
    fit_cpiri_structural_ranker_v2,
    iterative_repair,
)


class Evaluator:
    def __init__(self, x, y, mean, std, model):
        self.x, self.y, self.mean, self.std, self.model = x, y, mean, std, model
        self.cache = {}

    def metrics(self, adjacency):
        key = hashlib.sha256(adjacency.tobytes()).hexdigest()
        if key not in self.cache:
            prediction = self.model.predict(self.x, self.model.prepare(adjacency))
            prediction = prediction * self.std + self.mean
            self.cache[key] = {
                h: forecast_metrics(prediction[:, h // 5 - 1], self.y[:, h // 5 - 1])
                for h in HORIZONS
            }
        return self.cache[key]


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    data = load_data(ROOT)
    distance = geographic_distances(data.coordinates)
    cfg = json.loads((GRAPH_RUN / "config.json").read_text())
    with np.load(SOURCE / "selected_relationship_scores.npz") as arrays:
        scores = {name: arrays[name] for name in arrays.files}
    fit = build_cases(data.adjacency, distance, cfg, "fit")
    v3, _ = fit_cpiri_structural_ranker_v2(scores, fit)
    v4, settings = fit_cpiri_structural_ranker_ensemble(scores, fit, ensemble_size=5)
    v4.uncertainty_penalty = 1.0
    x, y, anchors, mean, std = official_windows(ROOT, data.sensor_ids, 128, split="test")
    model = AcceleratedDCRNN(ROOT / "outputs/models/dcrnn_metr_la_official.npz", "cpu")
    evaluator = Evaluator(x, y, mean, std, model)
    clean_metrics = evaluator.metrics(data.adjacency)
    eligible = off_diagonal(len(data.adjacency))
    clean_topology = data.adjacency > 0
    forecast_rows, repair_rows = [], []
    for seed in TEST_SEEDS:
        case = corrupt(data.adjacency, distance, 0.1, seed, STRATEGY, "mixed")
        graphs = {
            "corrupted": (case.adjacency, []),
            "iterative_v3": iterative_repair(case.adjacency, v3, 120, 120, 10),
            "uncertainty_v4": iterative_repair(case.adjacency, v4, 120, 120, 10),
        }
        corrupted_metrics = evaluator.metrics(case.adjacency)
        before = int(np.count_nonzero(((case.adjacency > 0) != clean_topology) & eligible))
        for method, (graph, edits) in graphs.items():
            after = int(np.count_nonzero(((graph > 0) != clean_topology) & eligible))
            repair_rows.append({"seed": seed, "method": method, "edits": len(edits),
                                "errors_before": before, "errors_after": after,
                                "net_errors_corrected": before - after,
                                "edit_precision": ((before + len(edits) - after) /
                                                   (2 * len(edits)) if edits else np.nan)})
            result = evaluator.metrics(graph)
            for horizon in HORIZONS:
                denominator = (corrupted_metrics[horizon]["mae"] -
                               clean_metrics[horizon]["mae"])
                forecast_rows.append({"seed": seed, "method": method,
                                      "horizon_minutes": horizon,
                                      "mae": result[horizon]["mae"],
                                      "rmse": result[horizon]["rmse"],
                                      "gap_recovered": ((corrupted_metrics[horizon]["mae"] -
                                                         result[horizon]["mae"]) / denominator)})
        pd.DataFrame(forecast_rows).to_csv(RUN / "forecast_metrics.csv", index=False)
        pd.DataFrame(repair_rows).to_csv(RUN / "repair_metrics.csv", index=False)
        print("seed", seed, "complete", flush=True)
    forecast = pd.DataFrame(forecast_rows)
    forecast_summary = (forecast.groupby(["method", "horizon_minutes"], as_index=False)
                        .agg(graphs=("seed", "nunique"), mae=("mae", "mean"),
                             rmse=("rmse", "mean"),
                             gap_recovered=("gap_recovered", "mean")))
    forecast_summary.to_csv(RUN / "forecast_summary.csv", index=False)
    repairs = pd.DataFrame(repair_rows)
    repair_summary = (repairs.groupby("method", as_index=False)
                      .agg(graphs=("seed", "nunique"), edits=("edits", "mean"),
                           errors_after=("errors_after", "mean"),
                           net_errors_corrected=("net_errors_corrected", "mean"),
                           edit_precision=("edit_precision", "mean")))
    repair_summary.to_csv(RUN / "repair_summary.csv", index=False)
    paired = forecast[forecast.horizon_minutes == 60].pivot(
        index="seed", columns="method", values="mae"
    )
    paired["v4_wins"] = paired["uncertainty_v4"] < paired["iterative_v3"]
    paired.to_csv(RUN / "paired.csv")
    (RUN / "protocol.json").write_text(json.dumps({
        "scope": "held-out graph-corruption final test",
        "strategy": STRATEGY, "rate": 0.1, "mode": "mixed",
        "fit_seeds": cfg["fit_seeds"], "validation_seeds": cfg["validation_seeds"],
        "test_seeds": list(TEST_SEEDS), "test_windows": len(anchors),
        "ranker": settings, "uncertainty_penalty": 1.0,
        "repair": {"remove": 120, "add": 120, "batch_size": 10},
        "test_labels_used_for_fitting_or_ranking": False,
        "test_labels_used_for_diagnostic_metrics": True,
    }, indent=2))
    print("\n", repair_summary.to_string(index=False), flush=True)
    print("\n", forecast_summary.to_string(index=False), flush=True)
    print("V4_WINS_60=", int(paired.v4_wins.sum()), "/", len(paired), flush=True)
    print("COMPLETE=", RUN, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
