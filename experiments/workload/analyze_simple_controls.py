"""Summarize matched repair controls and paired 2-hour-block intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def ratio(sae: np.ndarray, count: np.ndarray) -> float:
    return float(sae.sum(dtype=np.float64) / count.sum(dtype=np.float64))


def paired_interval(source: Path, control: Path, case_names: list[str],
                    method: str, *, seed: int = 7109,
                    replicates: int = 2000) -> dict:
    ranker_sae, control_sae, counts = [], [], []
    for name in case_names:
        with np.load(source / 'cases' / f'{name}_windows.npz') as arrays:
            ranker_sae.append(arrays['dcrnn_repaired_sae'][:, 2].astype(np.float64))
            counts.append(arrays['dcrnn_repaired_count'][:, 2].astype(np.int64))
        with np.load(control / 'cases' / f'{name}_{method}_windows.npz') as arrays:
            control_sae.append(arrays['sae'][:, 2].astype(np.float64))
            if not np.array_equal(counts[-1], arrays['count'][:, 2]):
                raise ValueError(f'Prediction masks differ in {name}')
    ranker_sae = np.stack(ranker_sae)
    control_sae = np.stack(control_sae)
    counts = np.stack(counts)
    windows = ranker_sae.shape[1]
    blocks = [np.arange(offset, min(offset + 2, windows))
              for offset in range(0, windows, 2)]
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for draw in range(replicates):
        selected_blocks = rng.integers(0, len(blocks), len(blocks))
        indices = np.concatenate([blocks[index] for index in selected_blocks])
        denominator = counts[:, indices].sum()
        deltas[draw] = (control_sae[:, indices].sum() -
                        ranker_sae[:, indices].sum()) / denominator
    return {
        'cases': case_names, 'method': method, 'horizon_minutes': 60,
        'windows_per_case': windows, 'independent_graph_seeds': len(case_names),
        'point_difference_mph_control_minus_ranker': ratio(
            control_sae - ranker_sae, counts),
        'block_bootstrap_95_percent_interval': np.quantile(deltas, [.025, .975]).tolist(),
        'block_hours': 2, 'bootstrap_draws': replicates,
        'bootstrap_seed': seed,
        'note': ('Same time blocks are resampled jointly across graph seeds. '
                 'Seeds share one sensor network and are not independent datasets.'),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = json.loads((args.controls / 'summary.json').read_text())
    if records['status'] != 'complete' or len(records['cases']) != 40:
        raise ValueError('Expected two methods over all 20 cases')
    intervals = []
    for strategy in ('random', 'distance_matched'):
        names = sorted({r['case'] for r in records['cases']
                        if r['strategy'] == strategy and r['mode'] == 'mixed'
                        and r['rate_percent'] == 10})
        if len(names) != 2:
            raise ValueError('Expected two graph seeds at 10% mixed damage')
        for method in ('random', 'pearson'):
            intervals.append(paired_interval(args.source, args.controls,
                                             names, method))
    result = {
        'status': 'complete', 'protocol': records['protocol'],
        'group_means': records['summary'],
        'mixed_10_percent_paired_intervals': intervals,
        'caveat': ('Budgets use evaluator-known injected error counts. '
                   'They are matched oracle-budget controls, not fully '
                   'deployable procedures or GTS/IDGL replications.'),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'status': result['status'],
                      'groups': len(result['group_means']),
                      'paired_intervals': intervals}, indent=2))


if __name__ == '__main__':
    main()
