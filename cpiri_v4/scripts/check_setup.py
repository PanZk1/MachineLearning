"""Check resources, alignment, CPU inference, and optionally ensemble fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph_repair.data import audit, load_data
from graph_repair.dcrnn import AcceleratedDCRNN, FrozenDCRNN, diffusion_terms, official_windows
from graph_repair.graphs import corrupt
from graph_repair.metrics import forecast_metrics
from graph_repair.scores import geographic_distances
from graph_repair.structural_repair import fit_cpiri_structural_ranker_ensemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-ensemble", action="store_true")
    parser.add_argument("--windows", type=int, default=4)
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("--windows must be positive")
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())
    for item in manifest["files"]:
        path = ROOT / item["destination"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Packaged source differs from manifest: {path}")
    data = load_data(ROOT)
    cfg = json.loads((ROOT / "resources/protocol/config.json").read_text())
    fit = set(cfg["fit_seeds"])
    validation = set(cfg["validation_seeds"])
    historical_test = set(cfg["test_seeds"]) | set(range(6901, 6911)) | set(range(7001, 7011))
    if fit & validation or fit & historical_test or validation & historical_test:
        raise ValueError("Fitting, validation and historical evaluation seeds overlap")
    with np.load(ROOT / "resources/attention/selected_relationship_scores.npz") as archive:
        scores = {key: archive[key] for key in archive.files}
    if any(value.shape != data.adjacency.shape or not np.isfinite(value).all()
           for value in scores.values()):
        raise ValueError("Invalid cached relationship score shape or values")
    x, y, anchors, mean, std = official_windows(
        ROOT, data.sensor_ids, args.windows, split="validation"
    )
    checkpoint = ROOT / "outputs/models/dcrnn_metr_la_official.npz"
    torch.set_num_threads(4)
    fast = AcceleratedDCRNN(checkpoint, "cpu")
    prediction = fast.predict(x, fast.prepare(data.adjacency)) * std + mean
    reference = FrozenDCRNN(checkpoint).predict(x, diffusion_terms(data.adjacency)) * std + mean
    delta = float(np.max(np.abs(prediction - reference)))
    if delta > 1e-3:
        raise ValueError(f"Inference implementations disagree: {delta}")
    report = {
        "scope": "Packaging smoke check, not new performance evidence",
        "data": audit(data), "validation_windows": len(anchors),
        "max_inference_difference_mph": delta,
        "clean_validation_mae60": forecast_metrics(prediction[:, 11], y[:, 11])["mae"],
        "test_accessed": False,
    }
    if args.smoke_ensemble:
        distance = geographic_distances(data.coordinates)
        fitting = [corrupt(data.adjacency, distance, 0.1, 6101, "distance_matched", "mixed")]
        ranker, settings = fit_cpiri_structural_ranker_ensemble(scores, fitting, ensemble_size=2)
        check = corrupt(data.adjacency, distance, 0.1, 6201, "distance_matched", "mixed")
        ranker.uncertainty_penalty = 1.0
        matrix = ranker(check.adjacency)
        if matrix.shape != data.adjacency.shape or not np.isfinite(matrix).all():
            raise ValueError("Ranker smoke check failed")
        report["smoke_ensemble"] = {"members": 2, "feature_count": settings["feature_count"]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
