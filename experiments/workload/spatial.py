"""Sensor-level view of the damage: is it spatially concentrated, and does
diagnosis follow the concentration?

Runs the frozen DCRNN on the clean and the 10%-corrupted graph, keeping
per-sensor 60-minute errors, then relates them to the injected edges.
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
import run_spectrum as R  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def node_errors(backbones, graph):
    """Per-sensor mean absolute error at the 60-minute horizon."""
    model, data = backbones.model, backbones.data
    model.set_graph(graph)
    sae = np.zeros(R.NODES)
    count = np.zeros(R.NODES)
    split = 'test' if backbones.split == 'test' else 'val'
    step = 11
    for offset in range(0, len(backbones.starts), backbones.batch_size):
        batch = data.batch(backbones.starts[offset:offset + backbones.batch_size],
                           split=split, device='cpu')
        predicted = backbones._forward(batch).cpu()
        # The frozen DCRNN returns a time-major tensor (T, B, N).
        pred = predicted[step].numpy()
        target = batch['target_original'][step].numpy()
        valid = np.isfinite(target) & (target != 0)
        delta = np.where(valid, pred.astype(np.float64) - target, 0.0)
        sae += np.abs(delta).sum(axis=0)
        count += valid.sum(axis=0)
    return sae / np.maximum(count, 1), count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    configure_device('cpu')
    verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', args.device)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with np.load(args.case) as z:
        corrupted = z['graph_corrupted']
        repaired = z['graph_repaired']
        spurious, missing = z['spurious'], z['missing']

    clean_err, count = node_errors(backbones, raw.adjacency)
    corrupt_err, _ = node_errors(backbones, corrupted)
    damage = corrupt_err - clean_err

    order = np.argsort(-damage)
    total = damage.sum()
    shares = np.cumsum(damage[order]) / total if total > 0 else np.zeros_like(damage)
    top10 = order[:10]

    spurious_pairs = np.argwhere(spurious)
    removed = (corrupted > 0) & (repaired == 0)
    incident_top = np.isin(spurious_pairs, top10).any(axis=1)
    rate_top = float(removed[spurious_pairs[incident_top, 0],
                             spurious_pairs[incident_top, 1]].mean()) if incident_top.any() else None
    rate_rest = float(removed[spurious_pairs[~incident_top, 0],
                              spurious_pairs[~incident_top, 1]].mean()) if (~incident_top).any() else None

    hours = None
    result = dict(
        case=str(args.case),
        clean_mae60=float(clean_err.mean()),
        corrupted_mae60=float(corrupt_err.mean()),
        damage_per_sensor=dict(zip(raw.sensor_ids, damage.round(4).tolist())),
        top10_sensors=[dict(sensor=raw.sensor_ids[i], damage=float(damage[i]),
                            rank=int(r)) for r, i in enumerate(top10)],
        top10_share_of_damage=float(shares[9]),
        top21_share_of_damage=float(shares[20]),
        positive_sensors=int((damage > 0).sum()),
        spurious_incident_to_top10=int(incident_top.sum()),
        removal_rate_top10=rate_top,
        removal_rate_rest=rate_rest,
    )

    # map
    lon, lat = raw.coordinates[:, 1], raw.coordinates[:, 0]
    fig, axis = plt.subplots(figsize=(6.4, 4.6))
    sc = axis.scatter(lon, lat, c=damage, cmap='YlOrRd', s=34 + 260 * np.clip(
        damage / max(damage.max(), 1e-6), 0, 1), edgecolor='#495057', lw=0.4)
    axis.scatter(lon[top10], lat[top10], s=90, facecolor='none',
                 edgecolor='#1C7ED6', lw=1.2, label='top-10 damaged sensors')
    for i in top10[:5]:
        axis.annotate(raw.sensor_ids[i], (lon[i], lat[i]), fontsize=7,
                      xytext=(4, 4), textcoords='offset points', color='#1C7ED6')
    axis.set_xlabel('longitude')
    axis.set_ylabel('latitude')
    axis.set_title('Extra 60-min error caused by 10% graph damage')
    fig.colorbar(sc, ax=axis, label='MAE increase (mph)', shrink=0.85)
    axis.legend(loc='lower left', fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'figure_map.png', bbox_inches='tight')
    plt.close(fig)

    R.write(out / 'spatial.json', result)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('damage_per_sensor', 'top10_sensors')}, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
