"""Evaluate clean-trained static or adaptive Graph WaveNet on spectrum windows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from graph_repair.data import load_data
from graph_repair.dcrnn import official_windows
from graph_repair.gwnet import CompactGraphWaveNet, random_walk_supports


def metrics(model, graph, x, y, mean, std, device, batch_size=64):
    support = None if graph is None else random_walk_supports(graph, device)
    absolute = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)
    count = np.zeros(3, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(x), batch_size):
            inputs = torch.from_numpy(np.ascontiguousarray(x[offset:offset + batch_size])).to(device)
            targets = torch.from_numpy(np.ascontiguousarray(y[offset:offset + batch_size])).to(device)
            predicted = model(inputs, support) * std + mean
            for index, step in enumerate((3, 6, 12)):
                target = targets[:, step - 1]
                forecast = predicted[:, step - 1]
                valid = torch.isfinite(target) & (target != 0)
                error = (forecast - target)[valid].double()
                absolute[index] += error.abs().sum().item()
                squared[index] += error.square().sum().item()
                count[index] += valid.sum().item()
    return {str(step): dict(horizon_minutes=step * 5,
                            mae=float(absolute[index] / count[index]),
                            rmse=float(np.sqrt(squared[index] / count[index])),
                            valid_targets=int(count[index]))
            for index, step in enumerate((3, 6, 12))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corrected-one-sided', type=Path, default=None,
                        help='Directory with direction-corrected ranker graph NPZs')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    parser.add_argument('--case-names', nargs='*', default=None,
                        help='Use named cases for a pilot; omit for all spectrum cases')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    (output / 'cases').mkdir(parents=True, exist_ok=True)
    raw = load_data(root)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if not checkpoint['reportable']:
        raise ValueError('Smoke-test checkpoint is not reportable')
    if checkpoint['graph_sha256'] != hashlib.sha256(raw.adjacency.tobytes()).hexdigest():
        raise ValueError('Training and evaluation reference graphs differ')
    model = CompactGraphWaveNet(**checkpoint['model_config']).to(args.device)
    graph_mode = checkpoint['model_config'].get('graph_mode', 'static')
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.eval()
    x, y, anchors, mean, std = official_windows(root, raw.sensor_ids, split='validation')
    if abs(mean - checkpoint['mean']) > 1e-6 or abs(std - checkpoint['std']) > 1e-6:
        raise ValueError('Train/evaluation scaler differs')
    from experiments.workload.run_spectrum import val_starts
    starts = val_starts()
    keep = np.isin(anchors - 12, starts)
    x, y, anchors = x[keep], y[keep], anchors[keep]
    if len(x) != 1691 or not np.array_equal(anchors - 12, starts):
        raise ValueError('Later-validation window mismatch')
    source_cases = sorted((args.source / 'cases').glob('*.json'))
    if args.case_names is not None:
        wanted = set(args.case_names)
        source_cases = [path for path in source_cases if path.stem in wanted]
        if len(source_cases) != len(wanted):
            raise ValueError('Some named cases are unavailable')
    elif len(source_cases) != 20:
        raise ValueError('Expected the complete 20-case spectrum')
    one_sided = [path for path in source_cases if not path.stem.startswith('mixed_')]
    if one_sided and graph_mode == 'static' and args.corrected_one_sided is None:
        raise ValueError('One-sided source repairs used incorrect budgets; '
                         'supply direction-corrected graph files')
    protocol = dict(checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    source=str(args.source.resolve()), split='later_validation',
                    windows=len(x), cases=[p.stem for p in source_cases],
                    model=f'compact {graph_mode}-graph Graph WaveNet adaptation',
                    graph_invariant=graph_mode == 'adaptive',
                    corrected_one_sided=(str(args.corrected_one_sided.resolve())
                                         if args.corrected_one_sided else None),
                    device=args.device)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Evaluation protocol drift')
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    clean_path = output / 'clean.json'
    if clean_path.exists():
        clean = json.loads(clean_path.read_text())
    else:
        clean = metrics(model, raw.adjacency if graph_mode == 'static' else None,
                        x, y, mean, std, args.device)
        clean_path.write_text(json.dumps(clean, indent=2))
        print('clean MAE60', clean['12']['mae'], flush=True)
    rows = []
    for case_path in source_cases:
        result_path = output / 'cases' / case_path.name
        if result_path.exists():
            rows.append(json.loads(result_path.read_text()))
            continue
        if graph_mode == 'adaptive':
            # The adaptive model has no graph input. Reusing one evaluation is
            # exact, not an approximation or a claim that repair changed it.
            result = dict(case=case_path.stem, corrupted=clean, repaired=clean,
                          graph_invariant=True)
        else:
            with np.load(case_path.with_name(case_path.stem + '_windows.npz')) as arrays:
                damaged = arrays['graph_corrupted']
                repaired = arrays['graph_repaired']
            if not case_path.stem.startswith('mixed_'):
                corrected_path = (args.corrected_one_sided / 'cases' /
                                  f'{case_path.stem}_ranker_corrected_graph.npz')
                with np.load(corrected_path) as arrays:
                    corrected = arrays['graph_repaired']
                if corrected.shape != repaired.shape:
                    raise ValueError('Corrected graph shape mismatch')
                repaired = corrected
            result = dict(case=case_path.stem,
                          corrupted=metrics(model, damaged, x, y, mean, std, args.device),
                          repaired=metrics(model, repaired, x, y, mean, std, args.device),
                          graph_invariant=False)
        result_path.write_text(json.dumps(result, indent=2))
        rows.append(result)
        print(case_path.stem, 'MAE60', result['corrupted']['12']['mae'],
              '->', result['repaired']['12']['mae'], flush=True)
    (output / 'summary.json').write_text(json.dumps(dict(
        status='complete', protocol=protocol, clean=clean, cases=rows), indent=2))


if __name__ == '__main__':
    main()
