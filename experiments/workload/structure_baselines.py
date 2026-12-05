"""Structure-learning baselines: what if we ignore the reference graph?

Three graphs built from training data only, evaluated with the same frozen
DCRNN and the same windows as the repair experiments:
  * correlation kNN  - top-k absolute Pearson neighbours (the classic
    feature-derived graph used as the input to GTS-style learners)
  * distance kNN     - top-k nearest detectors by great-circle distance
  * random           - Erdos-Renyi graph with matched edge count (control)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import (ROOT, PEER, np, torch, threadpool_limits, load_data,  # noqa: E402
                   DCRNNData, geographic_distances, configure_device,
                   verify_release)
from graph_repair.scores import masked_correlation  # noqa: E402
import run_spectrum as R  # noqa: E402

EDGES = 1515


def topk_graph(score, k_per_row, symmetric_union=True):
    n = len(score)
    graph = np.zeros((n, n), dtype=np.float32)
    masked = np.where(np.eye(n, dtype=bool), -np.inf, score)
    order = np.argsort(-masked, axis=1)[:, :k_per_row]
    for i in range(n):
        graph[i, order[i]] = 1.0
    if symmetric_union:
        graph = np.maximum(graph, graph.T)
    np.fill_diagonal(graph, 0)
    return graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    configure_device('cpu'); verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', args.device)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)

    train_speed = np.asarray(raw.values[:raw.train_end, :, 0], dtype=np.float64)
    correlation = masked_correlation(train_speed)
    distance = geographic_distances(raw.coordinates)
    k = max(1, EDGES // len(correlation))

    graphs = {
        'reference': raw.adjacency,
        'corr_knn': topk_graph(np.abs(correlation), k),
        'distance_knn': topk_graph(-distance, k),
        'random_erdos_renyi': topk_graph(np.random.default_rng(7101).random(
            (len(correlation), len(correlation))), k, symmetric_union=False),
    }
    results = {}
    for name, graph in graphs.items():
        metrics = R.summarize(backbones.dcrnn_windows(graph))
        edges = int(np.count_nonzero(graph) - np.count_nonzero(graph.diagonal()))
        overlap = 0
        if name != 'reference':
            overlap = int(np.count_nonzero((graph > 0) & (raw.adjacency > 0)
                                          & ~np.eye(len(graph), dtype=bool)))
        results[name] = dict(edges=edges, mae60=metrics['12']['mae'],
                             mae30=metrics['6']['mae'], mae15=metrics['3']['mae'],
                             reference_edges_recovered=overlap,
                             precision_vs_reference=overlap / max(edges, 1))
        np.savez_compressed(out / f'{name}.npz', graph=graph.astype(np.float32))
        print(f"{name:22s} edges={edges:5d} MAE60={metrics['12']['mae']:.3f}", flush=True)
    R.write(out / 'structure_baselines.json',
            dict(windows=len(backbones.starts), k_per_row=k, results=results,
                 note='Graphs are built from training data only; the forecaster is frozen.'))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
