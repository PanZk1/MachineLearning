"""Measure real CPiRi forward/backward cost before choosing training hardware.

This diagnostic does not train or save a forecasting checkpoint. It uses only
training observations and the unmodified official architecture. Batch size and
precision are explicit so a T4-safe setting can be measured rather than guessed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .data import load_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--train-backbone", action="store_true",
                        help="Also backpropagate through Sundial, as after official epoch 10")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/experiments/environment" / (
        "cpiri_profile_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    result = {"kind": "untrained-model training-cost diagnostic, not an experiment result",
              "device": device, "precision": args.precision, "batch_size": args.batch_size,
              "train_backbone": args.train_backbone,
              "history": 336, "horizon": 336, "nodes": 207,
              "optimizer_updates": 0, "steps": []}

    def sync() -> None:
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    try:
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable in this execution context")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.set_num_threads(4)
        torch.manual_seed(31415)
        data = load_data(root)
        anchors = data.anchors("train", 336, 336, stride=1,
                               limit=args.steps * args.batch_size)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(root / "CPiRi"))
        previous = Path.cwd()
        try:
            os.chdir(root / "CPiRi")
            from baselines.CPiRi.arch import CPiRi

            print(f"Loading CPiRi on {device}; batch={args.batch_size}, precision={args.precision}, all 207 sensors", flush=True)
            model = CPiRi(input_len=336, input_dim=1, output_len=336).to(device).train()
            if args.train_backbone:
                model.model.requires_grad_(True)
            amp_enabled = device == "cuda" and args.precision in ("float16", "bfloat16")
            amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(
                args.precision, torch.float32)
            scaler = torch.amp.GradScaler(
                "cuda", enabled=amp_enabled and args.precision == "float16")
            optimizer = torch.optim.SGD(
                model.parameters() if args.train_backbone else model.spital_att.parameters(), lr=0.0)
            for index, offset in enumerate(range(0, len(anchors), args.batch_size)):
                batch_anchors = anchors[offset:offset + args.batch_size]
                x, y = data.windows(batch_anchors, 336, 336, features=(0,))
                history = torch.from_numpy(x).to(device)
                target = torch.from_numpy(y).to(device)
                optimizer.zero_grad(set_to_none=True)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                sync()
                start = time.perf_counter()
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=amp_enabled):
                    prediction = model(history, train=True).squeeze(-1) * data.std + data.mean
                mask = torch.isfinite(target) & (target != 0)
                loss = (prediction[mask] - target[mask]).float().abs().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite masked training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradients = [p.grad for p in model.spital_att.parameters() if p.requires_grad]
                if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError("Missing or nonfinite spatial-module gradient")
                scaler.step(optimizer)
                scaler.update()
                sync()
                row = {"step": index + 1, "seconds": time.perf_counter() - start,
                       "masked_mae_untrained": float(loss.detach().cpu()),
                       "finite_gradients": True}
                if device == "cuda":
                    row["peak_tensor_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                result["steps"].append(row)
                print(json.dumps(row), flush=True)
            result["state"] = "complete"
            result["mean_step_seconds"] = float(np.mean([r["seconds"] for r in result["steps"]]))
            if device == "mps":
                result["final_driver_allocated_gib"] = torch.mps.driver_allocated_memory() / 2**30
            elif device == "cuda":
                result["peak_tensor_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        finally:
            os.chdir(previous)
    except Exception as error:
        result.update(state="failed", error=repr(error))
        raise
    finally:
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"PROFILE_RESULT={output}", flush=True)


if __name__ == "__main__":
    main()
