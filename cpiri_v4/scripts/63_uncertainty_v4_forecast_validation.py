"""Downstream validation of uncertainty-aware iterative graph repair."""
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
RUN = BASE / "results/63_uncertainty_v4_forecast_validation"
HORIZONS = (15, 30, 60)
sys.path.insert(0, str(ROOT))

from graph_repair.baselines import build_cases  # noqa: E402
from graph_repair.data import load_data  # noqa: E402
from graph_repair.dcrnn import AcceleratedDCRNN, official_windows  # noqa: E402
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
    validation = [case for case in build_cases(data.adjacency, distance, cfg, "validation")
                  if case.metadata["strategy"] == "distance_matched"]
    v3, _ = fit_cpiri_structural_ranker_v2(scores, fit)
    v4, settings = fit_cpiri_structural_ranker_ensemble(scores, fit, ensemble_size=5)
    v4.uncertainty_penalty = 1.0
    x, y, anchors, mean, std = official_windows(
        ROOT, data.sensor_ids, 64, split="validation"
    )
    model = AcceleratedDCRNN(ROOT / "outputs/models/dcrnn_metr_la_official.npz", "cpu")
    evaluator = Evaluator(x, y, mean, std, model)
    clean = evaluator.metrics(data.adjacency)
    rows = []
    for case in validation:
        graphs = {
            "corrupted": case.adjacency,
            "iterative_v3": iterative_repair(case.adjacency, v3, 120, 120, 10)[0],
            "uncertainty_v4": iterative_repair(case.adjacency, v4, 120, 120, 10)[0],
        }
        corrupt_metrics = evaluator.metrics(case.adjacency)
        for method, graph in graphs.items():
            result = evaluator.metrics(graph)
            for horizon in HORIZONS:
                denominator = corrupt_metrics[horizon]["mae"] - clean[horizon]["mae"]
                rows.append({"seed": case.metadata["seed"], "method": method,
                             "horizon_minutes": horizon,
                             "mae": result[horizon]["mae"], "rmse": result[horizon]["rmse"],
                             "gap_recovered": ((corrupt_metrics[horizon]["mae"] -
                                                result[horizon]["mae"]) / denominator)})
        print("seed", case.metadata["seed"], "complete", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RUN / "metrics.csv", index=False)
    summary = (frame.groupby(["method", "horizon_minutes"], as_index=False)
               .agg(graphs=("seed", "nunique"), mae=("mae", "mean"),
                    rmse=("rmse", "mean"), gap_recovered=("gap_recovered", "mean")))
    summary.to_csv(RUN / "summary.csv", index=False)
    paired = frame[frame.horizon_minutes == 60].pivot(
        index="seed", columns="method", values="mae"
    )
    paired["v4_wins"] = paired["uncertainty_v4"] < paired["iterative_v3"]
    paired.to_csv(RUN / "paired.csv")
    (RUN / "protocol.json").write_text(json.dumps({
        "scope": "validation-only downstream confirmation", "test_accessed": False,
        "fit_seeds": cfg["fit_seeds"], "validation_seeds": cfg["validation_seeds"],
        "validation_windows": len(anchors), "ranker": settings,
        "uncertainty_penalty": 1.0,
        "repair": {"remove": 120, "add": 120, "batch_size": 10},
    }, indent=2))
    print(summary.to_string(index=False), flush=True)
    print("V4_WINS_60=", int(paired.v4_wins.sum()), "/", len(paired), flush=True)
    print("COMPLETE=", RUN, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
