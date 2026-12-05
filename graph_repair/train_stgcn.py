"""Fit the compact STGCN on clean METR-LA and select a frozen checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .baselines import write_csv, write_json
from .data import load_data
from .dcrnn import official_windows
from .stgcn import STGCN, chebyshev_support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.stride) < 1:
        parser.error("Epochs and stride must be positive")
    root = Path(__file__).resolve().parents[1]
    data = load_data(root)
    x, y, anchors, mean, std = official_windows(root, data.sensor_ids, split="train", stride=args.stride)
    vx, vy, val_anchors, _, _ = official_windows(root, data.sensor_ids, 256, split="validation")
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "anchors.npz", train=anchors, validation=val_anchors)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    torch.set_num_threads(4)
    model = STGCN(len(data.sensor_ids)).to(args.device)
    support = torch.from_numpy(chebyshev_support(data.adjacency)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch_size = 32
    best = float("inf")
    history = []

    def masked_error(inputs, targets):
        speed = torch.from_numpy(np.ascontiguousarray(inputs[..., 0])).to(args.device)
        target = torch.from_numpy(targets).to(args.device)
        pred = model(speed, support) * std + mean
        valid = (target != 0) & torch.isfinite(target)
        error = torch.where(valid, (pred - target).abs(), 0)
        return error.sum(), valid.sum()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        shuffled = rng.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            idx = shuffled[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            error, n = masked_error(x[idx], y[idx])
            (error / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            total += error.detach().item()
            count += n.item()
        model.eval()
        val_total, val_count = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(vx), batch_size):
                error, n = masked_error(vx[start:start + batch_size], vy[start:start + batch_size])
                val_total += error.item()
                val_count += n.item()
        validation_mae = val_total / val_count
        history.append({"epoch": epoch, "train_mae": total / count, "validation_mae": validation_mae})
        print(history[-1], flush=True)
        checkpoint = out / "best.pt"
        if validation_mae < best:
            best = validation_mae
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        write_csv(out / "training_history.csv", history)
    write_json(out / "best.json", {
        "archive_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "model": "Compact STGCN adaptation with 12-step head",
        "model_seed": 7, "selected_epoch": best_epoch, "validation_mae": best,
        "train_windows": len(x), "validation_windows": len(vx),
        "train_stride": args.stride, "batch_size": batch_size,
        "device": args.device, "epochs": args.epochs, "learning_rate": 0.001,
        "training_graph": "Clean METR-LA",
    })


if __name__ == "__main__":
    main()
