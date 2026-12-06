"""Train compact static or adaptive Graph WaveNet on clean METR-LA series.

The checkpoint is selected on the earlier half of validation. The later
1,691 validation windows used by the repair spectrum remain untouched here.
This is an architecture adaptation, not a reproduction of published GWNet.
Adaptive mode learns its own sensor graph from training series and never uses
the supplied adjacency; it is an independent structure-learning comparator.
"""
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


def evaluate(model, supports, x, y, mean, std, device, batch_size):
    model.eval()
    absolute = count = 0.0
    with torch.no_grad():
        for offset in range(0, len(x), batch_size):
            inputs = torch.from_numpy(np.ascontiguousarray(x[offset:offset + batch_size])).to(device)
            targets = torch.from_numpy(np.ascontiguousarray(y[offset:offset + batch_size])).to(device)
            predicted = model(inputs, supports) * std + mean
            valid = torch.isfinite(targets) & (targets != 0)
            absolute += float((predicted - targets).abs()[valid].sum().item())
            count += int(valid.sum().item())
    return absolute / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--train-stride', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=7107)
    parser.add_argument('--graph-mode', choices=('static', 'adaptive'),
                        default='static')
    parser.add_argument('--train-limit', type=int, default=None,
                        help='Smoke test only; limited runs are not reportable')
    parser.add_argument('--val-limit', type=int, default=None,
                        help='Smoke test only; limited runs are not reportable')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'best.pt').exists():
        raise FileExistsError('Checkpoint already exists; choose a new output directory')
    if min(args.epochs, args.patience, args.train_stride, args.batch_size) < 1:
        raise ValueError('Epochs, patience, stride and batch size must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    raw = load_data(root)
    tx, ty, ta, mean, std = official_windows(root, raw.sensor_ids,
                                              split='train', stride=args.train_stride)
    vx, vy, va, _, _ = official_windows(root, raw.sensor_ids, split='validation')
    earlier = va < 25715
    vx, vy, va = vx[earlier], vy[earlier], va[earlier]
    if args.train_limit is not None:
        tx, ty, ta = tx[:args.train_limit], ty[:args.train_limit], ta[:args.train_limit]
    if args.val_limit is not None:
        vx, vy, va = vx[:args.val_limit], vy[:args.val_limit], va[:args.val_limit]
    if not len(tx) or not len(vx):
        raise ValueError('Empty train or early-validation windows')
    support = (random_walk_supports(raw.adjacency, args.device)
               if args.graph_mode == 'static' else None)
    model_config = dict(nodes=len(raw.sensor_ids), channels=16, skip_channels=64,
                        end_channels=128, blocks=2, layers=3, horizon=12,
                        dropout=0.1, graph_mode=args.graph_mode)
    model = CompactGraphWaveNet(**model_config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    history = []
    best, stale = float('inf'), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        absolute = count = 0.0
        order = rng.permutation(len(tx))
        for offset in range(0, len(tx), args.batch_size):
            index = order[offset:offset + args.batch_size]
            inputs = torch.from_numpy(np.ascontiguousarray(tx[index])).to(args.device)
            targets = torch.from_numpy(np.ascontiguousarray(ty[index])).to(args.device)
            predicted = model(inputs, support) * std + mean
            valid = torch.isfinite(targets) & (targets != 0)
            if not bool(valid.any()):
                continue
            loss = (predicted - targets).abs()[valid].mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            n = int(valid.sum().item())
            absolute += float(loss.detach().item()) * n
            count += n
        validation = evaluate(model, support, vx, vy, mean, std,
                              args.device, args.batch_size)
        row = dict(epoch=epoch, train_mae=absolute / count,
                   early_validation_mae=validation)
        history.append(row)
        (output / 'history.json').write_text(json.dumps(history, indent=2))
        print(row, flush=True)
        if validation < best - 1e-5:
            best, stale = validation, 0
            checkpoint = dict(model_state=model.state_dict(), model_config=model_config,
                              seed=args.seed, selected_epoch=epoch, mean=mean, std=std,
                              train_stride=args.train_stride, train_windows=len(tx),
                              early_validation_windows=len(vx),
                              graph_sha256=hashlib.sha256(raw.adjacency.tobytes()).hexdigest(),
                              scope=('clean-graph training' if args.graph_mode == 'static'
                                     else 'graph-free structure learning from training series') +
                                    '; no later-validation or test access',
                              reportable=args.train_limit is None and args.val_limit is None)
            torch.save(checkpoint, output / 'best.pt')
        else:
            stale += 1
            if stale >= args.patience:
                break
    (output / 'summary.json').write_text(json.dumps(dict(
        status='complete', best_early_validation_mae=best,
        epochs_ran=len(history), checkpoint=str(output / 'best.pt'),
        reportable=args.train_limit is None and args.val_limit is None), indent=2))


if __name__ == '__main__':
    main()
