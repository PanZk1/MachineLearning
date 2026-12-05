"""Evaluate a frozen predictor on matched clean, corrupted, and repaired graphs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import write_csv, write_json
from .data import load_data
from .dcrnn import AcceleratedDCRNN, FrozenDCRNN, diffusion_terms, official_windows
from .metrics import forecast_metrics

HORIZONS = (15, 30, 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices=("dcrnn", "stgcn"), default="dcrnn")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=128,
                        help="Evenly spaced test windows. Use 0 for all official test windows.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--methods", nargs="+", help="Evaluate only the named repair methods")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.windows < 0 or args.batch_size < 1:
        parser.error("Window count must be nonnegative and batch size must be positive")
    graph_run, out = args.graph_run.resolve(), args.run_dir.resolve()
    status = json.loads((graph_run / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("Expected a completed graph run")
    settings = json.loads((graph_run / "validation_selected.json").read_text())
    methods = args.methods or list(settings["scores"])
    if not set(methods) <= set(settings["scores"]) or len(methods) != len(set(methods)):
        parser.error("Repair methods must be unique and present in the graph run")
    config = json.loads((graph_run / "config.json").read_text())
    if not config.get("equal_budget_per_edit_type"):
        raise ValueError("Expected graphs from both repair policies")
    weight_record = json.loads(args.weights.with_suffix(".json").read_text())
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != weight_record["archive_sha256"]:
        raise ValueError("Weight archive does not match its verification record")
    root = Path(__file__).resolve().parents[1]
    data = load_data(root)
    inputs, targets, anchors, mean, std = official_windows(root, data.sensor_ids, args.windows or None)
    if args.model == "stgcn":
        from .stgcn import FrozenSTGCN

        model = FrozenSTGCN(args.weights, args.device, len(data.sensor_ids))
        prepare = model.prepare
    elif args.device == "cpu":
        model = FrozenDCRNN(args.weights)
        prepare = diffusion_terms
    else:
        model = AcceleratedDCRNN(args.weights, args.device)
        prepare = model.prepare
    cache = {}

    def measure(adjacency):
        key = hashlib.sha256(adjacency.tobytes()).hexdigest()
        if key not in cache:
            terms = prepare(adjacency)
            chunks = [model.predict(inputs[i:i + args.batch_size], terms)
                      for i in range(0, len(inputs), args.batch_size)]
            predictions = np.concatenate(chunks, axis=0) * std + mean
            cache[key] = {
                horizon: forecast_metrics(predictions[:, horizon // 5 - 1], targets[:, horizon // 5 - 1])
                for horizon in HORIZONS}
        return cache[key]

    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "provenance.json", {
        "graph_run": str(graph_run), "forecast_checkpoint": weight_record,
        "device": args.device, "batch_size": args.batch_size,
        "test_windows": len(anchors), "window_selection": "Evenly spaced in the official DCRNN test split",
        "normalization": {"mean": mean, "std": std, "fit_on": "Official DCRNN train input windows"},
        "corruption_rate": 0.1, "corruption_mode": "mixed",
        "repair_methods": methods,
        "model": args.model,
        "protocol": "Recompute supports for each adjacency. All graphs use identical test windows.",
    })
    np.save(out / "test_anchors.npy", anchors)
    write_json(out / "status.json", {"state": "running"})
    try:
        clean = measure(data.adjacency)
        print(f"Clean graph on {len(anchors)} test windows: {clean}", flush=True)
        write_json(out / "clean_metrics.json", clean)
        rows = []
        for strategy in config["strategies"]:
            for seed in config["test_seeds"]:
                stem = f"{strategy}__mixed__0.1__seed{seed}"
                graphs = graph_run / "graphs"
                with np.load(graphs / f"{stem}.npz", allow_pickle=False) as arrays:
                    corrupted = measure(arrays["corrupted"])
                variants = {("corrupted", "none"): corrupted}
                for method in methods:
                    for policy, suffix in (("validation_budget", "repair"), ("equal_budget", "equal_repair")):
                        with np.load(graphs / f"{stem}__{method}__{suffix}.npz", allow_pickle=False) as arrays:
                            variants[method, policy] = measure(arrays["adjacency"])
                for (method, policy), metrics in variants.items():
                    for horizon, result in metrics.items():
                        rows.append({
                            "strategy": strategy, "seed": seed, "method": method, "policy": policy,
                            "horizon_minutes": horizon, **result,
                            "mae_minus_clean": result["mae"] - clean[horizon]["mae"],
                            "mae_minus_corrupted": result["mae"] - corrupted[horizon]["mae"],
                            "rmse_minus_clean": result["rmse"] - clean[horizon]["rmse"],
                            "rmse_minus_corrupted": result["rmse"] - corrupted[horizon]["rmse"],
                        })
                write_csv(out / "forecast_metrics.csv", rows)
                print(f"{strategy} / {seed}: complete, {len(cache)} distinct graphs evaluated", flush=True)
        dimensions = ("strategy", "method", "policy", "horizon_minutes")
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[key] for key in dimensions)].append(row)
        summary = []
        for group, records in groups.items():
            row = {**dict(zip(dimensions, group)), "graph_seeds": len(records)}
            for metric in ("mae", "rmse", "mae_minus_clean", "mae_minus_corrupted",
                           "rmse_minus_clean", "rmse_minus_corrupted"):
                values = [record[metric] for record in records]
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values, ddof=1))
            summary.append(row)
        write_csv(out / "forecast_summary.csv", summary)
        write_json(out / "status.json", {"state": "complete", "rows": len(rows),
                                        "distinct_graphs": len(cache), "test_windows": len(anchors)})
        print(f"FORECAST_COMPLETE={out}", flush=True)
    except Exception as error:
        write_json(out / "status.json", {"state": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
