"""Workload expansion harness: damage spectrum, edge-level diagnosis, attribution.

Reuses the frozen, already-confirmed project assets only:
  * the peer DCRNN checkpoint (never updated)
  * the compact STGCN checkpoint trained on the clean graph
  * the frozen five-member edge ranker from fusion_multirate_20261204

Nothing here fits a new ranker or tunes a budget on the data it reports.
Corruption is drawn from the evaluator side; repair sees only the damaged graph,
the frozen ranker and validation-selected budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import (ROOT, PEER, np, torch, joblib, threadpool_limits,  # noqa: E402
                   load_data, DCRNNData, dcrnn, evaluation, core,
                   configure_device, verify_release, geographic_distances,
                   iterative_repair)
from graph_repair.graphs import corrupt  # noqa: E402
from graph_repair.metrics import ranking_metrics  # noqa: E402
from graph_repair.stgcn import FrozenSTGCN  # noqa: E402
from graph_repair.dcrnn import official_windows  # noqa: E402

NODES = 207
OFF = ~np.eye(NODES, dtype=bool)
RANKER = ROOT / 'outputs/experiments/fusion_multirate_20261204/ranker.joblib'
STGCN_CKPT = ROOT / 'outputs/models/stgcn_metr_la_seed7/best.pt'


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False,
                               default=lambda v: v.item()))


# ----------------------------------------------------------------------------- data
def val_starts() -> np.ndarray:
    return np.arange(25703, 27417 - 23, dtype=np.int64)


def test_starts(data) -> np.ndarray:
    return data.window_starts('test')


class Backbones:
    """Frozen predictors, loaded once."""

    def __init__(self, raw, data, split, device='cpu', limit=None):
        self.split = split
        self.device = device
        checkpoint, _, self.parameter_sha = evaluation._load_checkpoint(
            PEER / 'example/best.pt', data, None)
        self.model = dcrnn.build_model(raw.adjacency, seed=None, device='cpu',
                                       **checkpoint['model_config'])
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.freeze()
        self.data = data
        self.stgcn = FrozenSTGCN(STGCN_CKPT, 'cpu', NODES)
        split_name = 'test' if split == 'test' else 'validation'
        x, y, anchors, self.sg_mean, self.sg_std = official_windows(
            ROOT, raw.sensor_ids, split=split_name)
        starts = test_starts(data) if split == 'test' else val_starts()
        keep = np.isin(anchors - 12, starts)
        self.sg_x, self.sg_y, self.sg_starts = x[keep], y[keep], (anchors - 12)[keep]
        self.starts = starts
        if split == 'test':
            assert len(self.starts) == 6832
            assert len(self.sg_starts) == 6832
        else:
            assert len(self.starts) == 1691
        if limit is not None and limit < len(self.starts):
            chosen = np.linspace(0, len(self.starts) - 1, limit, dtype=int)
            self.starts = self.starts[chosen]
            self.sg_x, self.sg_y = self.sg_x[chosen], self.sg_y[chosen]
            self.sg_starts = self.sg_starts[chosen]
        assert np.array_equal(self.sg_starts, self.starts)
        if device == 'mps':
            from mps_inference import convert
            convert(self.model)
            audit = ROOT / 'outputs/experiments/fusion_mps_parity_20261205/results.json'
            assert json.loads(audit.read_text())['status'] == 'pass'
            assert torch.backends.mps.is_available(), 'No silent backend fallback'
        self.batch_size = 64 if device == 'mps' else 16

    def _forward(self, batch):
        if self.device == 'mps':
            with torch.no_grad():
                return self.data.inverse_scale(self.model(batch['x'].to('mps')))
        with torch.no_grad():
            return self.data.inverse_scale(self.model(batch['x']))

    # -- DCRNN -------------------------------------------------------------
    def dcrnn_windows(self, graph):
        model, data = self.model, self.data
        model.set_graph(graph)
        sae, sse, cnt = [], [], []
        batch_split = 'test' if self.split == 'test' else 'val'
        for offset in range(0, len(self.starts), self.batch_size):
            batch = data.batch(self.starts[offset:offset + self.batch_size],
                               split=batch_split, device='cpu')
            predicted = self._forward(batch).cpu()
            pred = predicted[[2, 5, 11]].numpy().transpose(1, 0, 2)
            target = batch['target_original'][[2, 5, 11]].numpy().transpose(1, 0, 2)
            valid = np.isfinite(target) & (target != 0)
            delta = np.where(valid, pred.astype(np.float64) - target, 0.0)
            sae.append(np.abs(delta).sum(axis=-1))
            sse.append(np.square(delta).sum(axis=-1))
            cnt.append(valid.sum(axis=-1))
        return dict(sae=np.concatenate(sae), sse=np.concatenate(sse),
                    count=np.concatenate(cnt))

    # -- STGCN -------------------------------------------------------------
    def stgcn_windows(self, graph):
        assert np.array_equal(self.sg_starts, self.starts), 'STGCN window mismatch'
        support = self.stgcn.prepare(graph)
        sae, sse, cnt = [], [], []
        for offset in range(0, len(self.sg_x), 64):
            predicted = self.stgcn.predict(self.sg_x[offset:offset + 64], support)
            predicted = predicted * self.sg_std + self.sg_mean
            target = self.sg_y[offset:offset + 64]
            valid = np.isfinite(target) & (target != 0)
            delta = np.where(valid, predicted - target, 0.0)
            sae.append(np.abs(delta).sum(axis=-1))
            sse.append(np.square(delta).sum(axis=-1))
            cnt.append(valid.sum(axis=-1))
        return dict(sae=np.concatenate(sae), sse=np.concatenate(sse),
                    count=np.concatenate(cnt))


def summarize(totals: dict) -> dict:
    """Point metrics for the three reported horizons.

    DCRNN arrays hold the three queried steps; STGCN arrays hold all 12 steps.
    The column choice is by width, so both backbones are read at 15/30/60 min.
    """
    width = totals['sae'].shape[1]
    columns = (2, 5, 11) if width == 12 else (0, 1, 2)
    out = {}
    for column, step in zip(columns, (3, 6, 12)):
        count = totals['count'][:, column].sum()
        out[str(step)] = dict(
            horizon_minutes=step * 5,
            mae=float(totals['sae'][:, column].sum() / count),
            rmse=float(np.sqrt(totals['sse'][:, column].sum() / count)),
            valid_targets=int(count))
    return out


# ------------------------------------------------------------------ diagnostics
def detection(ranker, case, budget):
    scores = ranker(case.adjacency)
    missing_pool = (case.adjacency == 0) & OFF
    spurious_pool = (case.adjacency > 0) & OFF
    pools = dict(missing=(case.missing[missing_pool], scores[missing_pool]),
                 spurious=(case.spurious[spurious_pool], -scores[spurious_pool]))
    result = {}
    for task, (labels, values) in pools.items():
        # A pure deletion/add-only case leaves one task without positives.
        if labels.sum() == 0 or labels.sum() == len(labels):
            result[task] = dict(candidates=int(len(labels)), positives=int(labels.sum()),
                                undefined=True)
            continue
        result[task] = ranking_metrics(labels, values, budget)
    return result


def structural(edited, reference, case, edited_ops):
    """Recovery quality: remaining errors plus edit-level precision/recall."""
    tp = fp = fn = 0
    for op in edited_ops:
        i, j = op['source'], op['target']
        if op['operation'] == 'remove':
            correct = case.spurious[i, j]
            tp += bool(correct)
            fp += (not correct)
        else:
            correct = case.missing[i, j]
            tp += bool(correct)
            fp += (not correct)
    fn = int(case.missing.sum() + case.spurious.sum() - tp)
    errors = int(np.count_nonzero(((edited > 0) != (reference > 0)) & OFF))
    return dict(remaining_errors=errors,
                edit_true_positive=tp, edit_false_positive=fp,
                edit_false_negative=fn,
                edit_precision=tp / max(tp + fp, 1),
                edit_recall=tp / max(tp + fn, 1),
                correct_rate=tp / max(len(edited_ops), 1))


# ------------------------------------------------------------------------ runner
def run_case(backbones, ranker, raw, case, path: Path, budgets=(1.0, 1.0),
             abs_budget=None):
    if path.exists():
        return json.loads(path.read_text()), True
    began = time.monotonic()
    observed = case.adjacency
    print(f'{path.stem}: evaluating damaged graph', flush=True)
    corrupted_d = backbones.dcrnn_windows(observed)
    corrupted_s = backbones.stgcn_windows(observed)
    print(f'{path.stem}: damaged MAE60 {summarize(corrupted_d)["12"]["mae"]:.3f}', flush=True)
    det = detection(ranker, case, max(1, int(case.metadata['deleted']),
                                      int(case.metadata['added'])))
    if abs_budget is None:
        remove_budget = int(round(budgets[0] * case.metadata['deleted']))
        add_budget = int(round(budgets[1] * case.metadata['added']))
    else:
        # One-sided damage: the metadata counts cannot express a directional
        # budget, so the caller states the two edit counts explicitly.
        remove_budget, add_budget = abs_budget
    t0 = time.monotonic()
    repaired, edits = iterative_repair(observed, ranker, remove_budget, add_budget, 10)
    repair_seconds = time.monotonic() - t0
    print(f'{path.stem}: repaired {len(edits)} edits in {repair_seconds:.0f}s, '
          f'evaluating', flush=True)
    repaired_d = backbones.dcrnn_windows(repaired)
    repaired_s = backbones.stgcn_windows(repaired)
    result = dict(
        status='complete',
        case=case.metadata,
        windows=int(len(backbones.starts)),
        repair_seconds=round(repair_seconds, 1),
        elapsed_seconds=round(time.monotonic() - began, 1),
        budgets=dict(remove=remove_budget, add=add_budget, scale=list(budgets),
                     absolute=list(abs_budget) if abs_budget else None),
        dcrnn=dict(corrupted=summarize(corrupted_d), repaired=summarize(repaired_d)),
        stgcn=dict(corrupted=summarize(corrupted_s), repaired=summarize(repaired_s)),
        detection=det,
        structure=dict(
            corrupted_errors=int(np.count_nonzero(((observed > 0) != (raw.adjacency > 0)) & OFF)),
            repaired=structural(repaired, raw.adjacency, case, edits)),
        graph_sha256=dict(corrupted=hashlib.sha256(observed.tobytes()).hexdigest(),
                          repaired=hashlib.sha256(repaired.tobytes()).hexdigest()),
    )
    np.savez_compressed(path.with_name(path.stem + '_windows.npz'),
                        graph_corrupted=observed.astype(np.float32),
                        graph_repaired=repaired.astype(np.float32),
                        dcrnn_corrupted_sae=corrupted_d['sae'],
                        dcrnn_corrupted_sse=corrupted_d['sse'],
                        dcrnn_corrupted_count=corrupted_d['count'],
                        dcrnn_repaired_sae=repaired_d['sae'],
                        dcrnn_repaired_sse=repaired_d['sse'],
                        dcrnn_repaired_count=repaired_d['count'],
                        stgcn_corrupted_sae=corrupted_s['sae'],
                        stgcn_corrupted_count=corrupted_s['count'],
                        stgcn_repaired_sae=repaired_s['sae'],
                        stgcn_repaired_count=repaired_s['count'],
                        missing=case.missing, spurious=case.spurious)
    write(path, result)
    print(f"{path.stem}: corrupt {result['dcrnn']['corrupted']['12']['mae']:.3f} "
          f"-> repair {result['dcrnn']['repaired']['12']['mae']:.3f} "
          f"({result['elapsed_seconds']}s)", flush=True)
    return result, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--rates', type=float, nargs='+', default=[0.02, 0.05, 0.10, 0.20, 0.30])
    parser.add_argument('--seeds', type=int, nargs='+', default=[6251, 6252])
    parser.add_argument('--strategies', nargs='+', default=['random', 'distance_matched'])
    parser.add_argument('--modes', nargs='+', default=['mixed'])
    parser.add_argument('--repair-scale', type=float, nargs=2, default=[1.0, 1.0])
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--window-limit', type=int, default=None)
    parser.add_argument('--force-budget', type=int, nargs=2, default=None,
                        help='absolute remove/add budgets, ignoring metadata counts')
    parser.add_argument('--grid', type=Path, default=None,
                        help='JSON list of {mode, strategy, rate, seed} cases')
    args = parser.parse_args()

    configure_device('cpu')
    verify_release()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = Backbones(raw, data, args.split, args.device, args.window_limit)
    ranker = joblib.load(RANKER)
    if args.grid:
        specs = json.loads(args.grid.read_text())
    else:
        specs = [dict(mode=mode, strategy=strategy, rate=rate, seed=seed)
                 for mode in args.modes for strategy in args.strategies
                 for rate in args.rates for seed in args.seeds]
    protocol = dict(
        scope='workload expansion: damage spectrum and edge-level diagnosis',
        split=args.split, specs=specs, windows=int(len(backbones.starts)),
        repair_scale=args.repair_scale, force_budget=args.force_budget,
        device=args.device, window_limit=args.window_limit,
        ranker_sha256=sha(RANKER), stgcn_sha256=sha(STGCN_CKPT),
        dcrnn_parameter_sha=backbones.parameter_sha,
        ranker_fit_damage_levels=[0.02, 0.05, 0.10],
        note='Ranker is frozen; no fitting or budget tuning on reported cases.')
    if (out / 'protocol.json').exists():
        assert json.loads((out / 'protocol.json').read_text()) == protocol, 'Protocol drift'
    else:
        write(out / 'protocol.json', protocol)

    clean_path = out / f'clean_{args.split}.json'
    if not clean_path.exists():
        clean = dict(status='complete',
                     dcrnn=summarize(backbones.dcrnn_windows(raw.adjacency)),
                     stgcn=summarize(backbones.stgcn_windows(raw.adjacency)))
        write(clean_path, clean)
        print('clean DCRNN MAE60', clean['dcrnn']['12']['mae'], flush=True)

    (out / 'cases').mkdir(exist_ok=True)
    for spec in specs:
        case = corrupt(raw.adjacency, geographic_distances(raw.coordinates),
                       float(spec['rate']), int(spec['seed']),
                       spec['strategy'], spec['mode'])
        name = f"{spec['mode']}_{spec['strategy']}_r{int(round(float(spec['rate'])*100)):02d}_s{spec['seed']}"
        run_case(backbones, ranker, raw, case, out / 'cases' / f'{name}.json',
                 tuple(args.repair_scale), args.force_budget)
    write(out / 'status.json', dict(state='complete', finished=time.time()))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
