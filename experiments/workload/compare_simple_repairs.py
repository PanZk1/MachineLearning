"""Matched, validation-only repair controls for the existing damage spectrum.

Random and Pearson scores replace only the edge diagnostic. Both controls use
the same damaged graph, add/remove counts, batch editor, new-edge weight rule,
frozen DCRNN, target mask, and evaluation windows as the reported ranker.
The edit counts are evaluator-known oracle budgets, not deployable estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_spectrum import (Backbones, DCRNNData, PEER, RANKER, ROOT, configure_device,
                          joblib, load_data, structural, summarize, threadpool_limits,
                          verify_release)
from graph_repair.scores import masked_correlation
from graph_repair.structural_repair import iterative_repair


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path,
                        default=ROOT / 'outputs/experiments/workload_spectrum_20261205')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'outputs/experiments/simple_repair_controls_20261205')
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    parser.add_argument('--all-cases', action='store_true',
                        help='Run all 20 spectrum cases instead of the four 10% mixed cases')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cases').mkdir(exist_ok=True)

    configure_device('cpu')
    verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    forecasters = Backbones(raw, data, 'val', args.device)
    assert len(forecasters.starts) == 1691

    # Only training-period speed is available to the heuristic scorer.
    speed = raw.values[:raw.train_end, :, 0]
    pearson = np.nan_to_num(masked_correlation(speed), nan=0.0).astype(np.float64)
    if args.all_cases:
        cases = sorted((source / 'cases').glob('*.json'))
        assert len(cases) == 20, f'Expected 20 spectrum cases, got {len(cases)}'
    else:
        cases = sorted((source / 'cases').glob('mixed_*_r10_s625?.json'))
        assert len(cases) == 4, f'Expected four existing 10% mixed cases, got {len(cases)}'
    protocol = dict(scope='matched validation-only simple repair controls',
                    source=str(source), cases=[p.stem for p in cases],
                    source_protocol_sha256=digest(source / 'protocol.json'),
                    dcrnn_parameter_sha=forecasters.parameter_sha,
                    training_speed_rows=int(raw.train_end), windows=1691,
                    device=args.device, methods=['random', 'pearson'],
                    random_seed_rule=('SHA256(case name), first four bytes' if args.all_cases
                                      else '810000 + corruption seed + 10000 if distance matched'),
                    budget='evaluator-known deleted and added counts; oracle control',
                    edge_weights='same incident-median rule as reported ranker',
                    selection='no method or budget selected on these evaluation windows')
    if args.all_cases:
        protocol['one_sided_ranker'] = 'recomputed with direction-correct budget'
    path = output / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Protocol drift'
    else:
        write(path, protocol)

    rows = []
    ranker = None
    for case_path in cases:
        case_record = json.loads(case_path.read_text())
        with np.load(case_path.with_name(case_path.stem + '_windows.npz')) as z:
            observed = z['graph_corrupted'].copy()
            missing = z['missing'].copy()
            spurious = z['spurious'].copy()
            existing_sae = z['dcrnn_repaired_sae'].copy()
            existing_count = z['dcrnn_repaired_count'].copy()
        assert observed.shape == (207, 207)
        assert np.array_equal(existing_count.shape, (1691, 3))
        case = type('CaseMasks', (), {'missing': missing, 'spurious': spurious})()
        add_budget = int(missing.sum())
        remove_budget = int(spurious.sum())
        assert add_budget + remove_budget > 0
        assert add_budget == int(case_record['case']['deleted'])
        assert remove_budget == int(case_record['case']['added'])
        if case_record['case']['mode'] == 'mixed':
            current = case_record['dcrnn']['repaired']['12']['mae']
            assert abs(existing_sae[:, 2].sum() / existing_count[:, 2].sum() - current) < 1e-5
        else:
            # The source spectrum used its symmetric-budget convention for
            # one-sided cases. Recompute the ranker with the same correct
            # remove/add counts used by both controls below.
            if ranker is None:
                ranker = joblib.load(RANKER)
            ranker_path = output / 'cases' / f'{case_path.stem}_ranker_corrected.json'
            ranker_graph_path = output / 'cases' / f'{case_path.stem}_ranker_corrected_graph.npz'
            if ranker_path.exists():
                saved = json.loads(ranker_path.read_text())
                current = saved['dcrnn']['12']['mae']
                if not ranker_graph_path.exists():
                    graph, _ = iterative_repair(
                        observed, ranker, remove_budget, add_budget, batch_size=10)
                    if hashlib.sha256(graph.tobytes()).hexdigest() != saved['graph_sha256']:
                        raise ValueError('Direction-corrected graph does not reproduce')
                    np.savez_compressed(ranker_graph_path,
                                        graph_repaired=graph.astype(np.float32))
            else:
                ranker_graph, ranker_edits = iterative_repair(
                    observed, ranker, remove_budget, add_budget, batch_size=10)
                ranker_totals = forecasters.dcrnn_windows(ranker_graph)
                assert np.array_equal(ranker_totals['count'], existing_count)
                ranker_record = dict(
                    case=case_path.stem, method='ranker_corrected',
                    budgets=dict(remove=remove_budget, add=add_budget),
                    dcrnn=summarize(ranker_totals),
                    structure=structural(ranker_graph, raw.adjacency, case, ranker_edits),
                    graph_sha256=hashlib.sha256(ranker_graph.tobytes()).hexdigest())
                write(ranker_path, ranker_record)
                np.savez_compressed(ranker_graph_path,
                                    graph_repaired=ranker_graph.astype(np.float32))
                current = ranker_record['dcrnn']['12']['mae']
                print(case_path.stem, 'ranker_corrected', 'MAE60', round(current, 4),
                      flush=True)

        for method in ('random', 'pearson'):
            result_path = output / 'cases' / f'{case_path.stem}_{method}.json'
            if result_path.exists():
                record = json.loads(result_path.read_text())
                rows.append(record)
                continue
            if method == 'random':
                if args.all_cases:
                    seed = int.from_bytes(hashlib.sha256(case_path.stem.encode()).digest()[:4],
                                          byteorder='big')
                else:
                    seed = 810000 + int(case_record['case']['seed'])
                    seed += 10000 if case_record['case']['strategy'] == 'distance_matched' else 0
                score = np.random.default_rng(seed).random(observed.shape)
            else:
                seed, score = None, pearson
            repaired, edits = iterative_repair(observed, lambda _graph: score,
                                               remove_budget, add_budget, batch_size=10)
            metrics = forecasters.dcrnn_windows(repaired)
            assert np.array_equal(metrics['count'], existing_count)
            structure = structural(repaired, raw.adjacency, case, edits)
            record = dict(case=case_path.stem, strategy=case_record['case']['strategy'],
                          mode=case_record['case']['mode'],
                          rate_percent=round(100 * case_record['case']['rate']),
                          method=method, seed=seed,
                          budgets=dict(remove=remove_budget, add=add_budget),
                          windows=1691, dcrnn=summarize(metrics), structure=structure,
                          current_ranker_mae60=float(current),
                          mae60_difference_from_current=float(
                              metrics['sae'][:, 2].sum() / metrics['count'][:, 2].sum() - current),
                          graph_sha256=hashlib.sha256(repaired.tobytes()).hexdigest())
            np.savez_compressed(result_path.with_name(result_path.stem + '_windows.npz'),
                                sae=metrics['sae'], sse=metrics['sse'], count=metrics['count'],
                                graph=repaired.astype(np.float32))
            write(result_path, record)
            rows.append(record)
            print(case_path.stem, method, 'MAE60', round(record['dcrnn']['12']['mae'], 4),
                  'remaining errors', structure['remaining_errors'], flush=True)

    summary = []
    groups = sorted({(r['strategy'], r['mode'], r['rate_percent'], r['method'])
                     for r in rows}) if args.all_cases else [
                         (strategy, 'mixed', 10, method)
                         for strategy in ('random', 'distance_matched')
                         for method in ('random', 'pearson')]
    for strategy, mode, rate_percent, method in groups:
            group = [r for r in rows if r['strategy'] == strategy and
                     r.get('mode', 'mixed') == mode and
                     r.get('rate_percent', 10) == rate_percent and r['method'] == method]
            assert group
            summary.append(dict(strategy=strategy, mode=mode,
                                rate_percent=rate_percent, method=method, cases=len(group),
                                mae60_mean=float(np.mean([r['dcrnn']['12']['mae'] for r in group])),
                                current_ranker_mae60_mean=float(np.mean(
                                    [r['current_ranker_mae60'] for r in group])),
                                remaining_errors_mean=float(np.mean(
                                    [r['structure']['remaining_errors'] for r in group])),
                                edit_precision_mean=float(np.mean(
                                    [r['structure']['edit_precision'] for r in group]))))
    write(output / 'summary.json', dict(status='complete', protocol=protocol,
                                        summary=summary, cases=rows))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
