"""Extra figures for the report: adjacency anatomy, diagnosis separability,
and a forecast trace on the worst-hit day.

All three read the frozen DCRNN and the already-confirmed 10% case; nothing new
is fitted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import (ROOT, PEER, np, torch, joblib, threadpool_limits,  # noqa: E402
                   load_data, DCRNNData, configure_device, verify_release)
import run_spectrum as R  # noqa: E402
from graph_repair.metrics import ranking_metrics  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

CASE = 'mixed_random_r10_s6251'
RANKER_PATH = ROOT / 'outputs/experiments/fusion_multirate_20261204/ranker.joblib'


def adjacency_panel(out: Path, clean, corrupted, repaired, spurious, missing):
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0))
    off = ~np.eye(len(clean), dtype=bool)
    panels = [('clean reference', clean, 'Greys'),
              ('damaged (10% mixed)', corrupted, 'Greys'),
              ('repaired', repaired, 'Greys')]
    for axis, (title, graph, cmap) in zip(axes[:3], panels):
        axis.imshow((graph > 0) & off, cmap=cmap, interpolation='nearest')
        axis.set_title(title, fontsize=9)
        axis.set_xticks([]); axis.set_yticks([])
    error = np.zeros_like(clean)
    error[(corrupted > 0) & (clean == 0) & off] = 1     # injected
    error[(corrupted == 0) & (clean > 0) & off] = -1    # deleted
    residual = np.zeros_like(clean)
    residual[(repaired > 0) & (clean == 0) & off] = 1
    residual[(repaired == 0) & (clean > 0) & off] = -1
    axis = axes[3]
    axis.imshow(residual, cmap='coolwarm', vmin=-1, vmax=1, interpolation='nearest')
    axis.set_title('what is still wrong after repair', fontsize=9)
    axis.set_xticks([]); axis.set_yticks([])
    fig.suptitle('Adjacency anatomy (red = extra edge, blue = missing edge)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'fig_adjacency.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


def diagnosis_panel(out: Path, ranker, case):
    scores = ranker(case.adjacency)
    absent = (case.adjacency == 0) & (~np.eye(len(scores), dtype=bool))
    present = (case.adjacency > 0) & (~np.eye(len(scores), dtype=bool))
    miss_scores, miss_labels = scores[absent], case.missing[absent]
    spur_scores, spur_labels = -scores[present], case.spurious[present]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    axis = axes[0]
    bins = np.linspace(0, 1, 40)
    axis.hist(miss_scores[~miss_labels], bins=bins, density=True, alpha=0.55,
              color='#ADB5BD', label='honest absent pairs')
    axis.hist(miss_scores[miss_labels], bins=bins, density=True, alpha=0.65,
              color='#1C7ED6', label='truly missing edges')
    axis.set_yscale('log')
    axis.set_xlabel('score for "this edge should exist"')
    axis.set_ylabel('density (log)')
    axis.legend(fontsize=8, frameon=False)
    axis.set_title('a. score separation, missing side', fontsize=9)

    axis = axes[1]
    for scores_i, labels_i, colour, tag in (
            (spur_scores, spur_labels, '#E8590C', 'injected edges'),
            (miss_scores, miss_labels, '#1C7ED6', 'missing edges')):
        precision, recall, _ = precision_recall_curve(labels_i, scores_i)
        axis.plot(recall, precision, color=colour, lw=1.8, label=tag)
        axis.axhline(labels_i.mean(), color=colour, lw=0.8, ls=':')
    axis.set_xlabel('recall')
    axis.set_ylabel('precision')
    axis.set_ylim(0, 1.02)
    axis.legend(fontsize=8, frameon=False)
    axis.set_title('b. precision-recall, 10% mixed damage', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'fig_scores.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


def worst_day_trace(out: Path, backbones, case_path: Path, data_index, raw):
    with np.load(case_path) as z:
        corrupted, repaired = z['graph_corrupted'], z['graph_repaired']
        delta = z['dcrnn_corrupted_sae'][:, 2] - z['dcrnn_repaired_sae'][:, 2]
    blocks = len(delta) // 288
    day_gain = np.array([delta[i * 288:(i + 1) * 288].sum() for i in range(blocks)])
    day = int(np.argmax(day_gain))
    starts = backbones.starts[day * 288:(day + 1) * 288]

    curves = {}
    for tag, graph in (('clean', raw.adjacency), ('damaged', corrupted),
                       ('repaired', repaired)):
        model = backbones.model
        model.set_graph(graph)
        preds, truth = [], []
        for offset in range(0, len(starts), 32):
            batch = backbones.data.batch(starts[offset:offset + 32], split='val',
                                         device='cpu')
            with torch.no_grad():
                predicted = backbones.data.inverse_scale(
                    model(batch['x'].to(backbones.device))).cpu()
            # Time-major output: pick the 60-minute slice, then batch.
            preds.append(predicted[11].numpy())
            truth.append(batch['target_original'][11].numpy())
        curves[tag] = (np.concatenate(preds), np.concatenate(truth))

    pred_clean = curves['clean'][0]
    damage = np.nanmean(
        np.abs(curves['damaged'][0] - curves['damaged'][1])
        - np.abs(pred_clean - curves['clean'][1]), axis=0)
    sensor = int(np.nanargmax(damage))

    times = data_index[starts + 12]
    fig, axis = plt.subplots(figsize=(8.2, 3.2))
    axis.plot(times, curves['clean'][1][:, sensor], color='#212529', lw=1.8,
              label='observed speed')
    axis.plot(times, curves['clean'][0][:, sensor], color='#2F9E44', lw=1.2,
              ls='--', label='frozen DCRNN, clean graph')
    axis.plot(times, curves['damaged'][0][:, sensor], color='#E8590C', lw=1.2,
              ls=':', label='same model, damaged graph')
    axis.plot(times, curves['repaired'][0][:, sensor], color='#1C7ED6', lw=1.4,
              label='after repair')
    axis.set_ylabel('speed (mph)')
    axis.set_title(f'60-minute-ahead forecast on the worst-hit day, sensor {raw.sensor_ids[sensor]}',
                   fontsize=9)
    axis.legend(fontsize=7.5, frameon=False, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / 'fig_trace.png', bbox_inches='tight', dpi=200)
    plt.close(fig)
    return dict(day=int(day), sensor=raw.sensor_ids[sensor],
                sensor_index=sensor, day_gain=float(day_gain[day]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    configure_device('cpu'); verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', args.device)
    ranker = joblib.load(RANKER_PATH)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    case_path = ROOT / 'outputs/experiments/workload_spectrum_20261205/cases' / f'{CASE}_windows.npz'
    with np.load(case_path) as z:
        corrupted, repaired = z['graph_corrupted'], z['graph_repaired']
        spurious, missing = z['spurious'], z['missing']
    from graph_repair.graphs import Corruption
    case = Corruption(corrupted, missing, spurious, {})
    adjacency_panel(out, raw.adjacency, corrupted, repaired, spurious, missing)
    diagnosis_panel(out, ranker, case)

    import pandas as pd, tables
    with tables.open_file(ROOT / 'DCRNN/data/metr-la.h5') as handle:
        index = pd.to_datetime(handle.root.df.axis1[:])
    info = worst_day_trace(out, backbones, case_path, index, raw)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
