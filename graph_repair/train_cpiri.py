"""Resumable CPiRi training using the official forecasting forward.

No graph or injected-error labels enter training.  The same entry point serves
the small checked pilot, a T4-adapted extended run, and an official-schedule
reproduction.  The run manifest records temporal coverage, precision and
whether/when the pretrained Sundial backbone is unfrozen so that those scopes
cannot be confused in a report.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

from .data import load_data, audit


def write_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def save_checkpoint(path: Path, value: dict) -> None:
    # Stage locally, then publish a complete file. A dropped Drive connection
    # cannot turn the previous last.pt into a partially serialized checkpoint.
    with tempfile.TemporaryDirectory(prefix="cpiri_save_") as folder:
        stage = Path(folder) / "checkpoint.pt"
        torch.save(value, stage)
        temp = path.with_name(path.name + ".tmp")
        shutil.copyfile(stage, temp)
        os.replace(temp, path)


def rng_state() -> dict:
    result = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        result["mps"] = torch.mps.get_rng_state()
    return result


def restore_rng(state: dict) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if "cuda" in state:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


@contextmanager
def fixed_validation_noise(seed: int):
    state = rng_state()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        restore_rng(state)


def masked_error(prediction: torch.Tensor, target: torch.Tensor) -> tuple:
    valid = torch.isfinite(target) & (target != 0)
    if not bool(valid.any()):
        raise ValueError("Batch contains no valid targets")
    # Accumulate in float32 even when the forward uses AMP.  Summing millions
    # of valid targets in float16 can otherwise overflow a perfectly finite
    # mean loss.
    error = (prediction[valid] - target[valid]).float()
    if not bool(torch.isfinite(error).all()):
        raise ValueError("Nonfinite prediction on a valid target")
    return error.abs().sum(), error.square().sum(), int(valid.sum().item())


def model_batch(model, data, anchors: np.ndarray, cfg: dict, device: str,
                training: bool, amp_context) -> tuple:
    x, y = data.windows(anchors, cfg["input_length"], cfg["output_length"], features=(0,))
    x = torch.from_numpy(x).to(device)
    y = torch.from_numpy(y).to(device)
    # The original model uses one flow sample in training and averages 20
    # samples in evaluation. Return predictions in original speed units.
    with amp_context():
        prediction = model(x, train=training).squeeze(-1) * data.std + data.mean
    return masked_error(prediction, y)


def evaluate(model, data, anchors: np.ndarray, cfg: dict, device: str,
             amp_context) -> dict:
    model.eval()
    absolute = squared = 0.0
    count = 0
    with fixed_validation_noise(cfg["validation_seed"]), torch.no_grad():
        batch_size = cfg.get("validation_batch_size", cfg["batch_size"])
        for start in range(0, len(anchors), batch_size):
            a, s, n = model_batch(model, data, anchors[start:start + batch_size],
                                  cfg, device, training=False, amp_context=amp_context)
            absolute += float(a.item())
            squared += float(s.item())
            count += n
    return {"mae": absolute / count, "rmse": math.sqrt(squared / count), "valid_targets": count}


def normalized_config(raw: dict) -> dict:
    """Add backward-compatible defaults and validate the experimental scope."""
    cfg = dict(raw)
    cfg.setdefault("train_stride", 1)
    cfg.setdefault("validation_stride", 1)
    cfg.setdefault("validation_batch_size", cfg["batch_size"])
    cfg.setdefault("validation_every", 1)
    cfg.setdefault("checkpoint_every", 1)
    cfg.setdefault("finetune_backbone_epoch", None)
    cfg.setdefault("early_stopping_patience", None)
    cfg.setdefault("early_stopping_min_delta", 0.0)
    cfg.setdefault("train_windows", None)
    cfg.setdefault("validation_windows", None)
    cfg.setdefault("backbone", "frozen pretrained Sundial")
    if not (1 <= int(cfg["epochs"]) <= 100):
        raise ValueError("epochs must be between 1 and 100")
    for name in ("batch_size", "validation_batch_size", "train_stride",
                 "validation_stride", "validation_every", "checkpoint_every"):
        if int(cfg[name]) < 1:
            raise ValueError(f"{name} must be positive")
    for name in ("train_windows", "validation_windows"):
        if cfg[name] is not None and int(cfg[name]) < 1:
            raise ValueError(f"{name} must be null or positive")
    finetune = cfg["finetune_backbone_epoch"]
    if finetune is not None and not (1 <= int(finetune) <= int(cfg["epochs"])):
        raise ValueError("finetune_backbone_epoch must fall within the training run")
    if cfg["precision"] not in ("float32", "float16", "bfloat16"):
        raise ValueError("precision must be float32, float16 or bfloat16")
    return cfg


def selected_anchors(data, split: str, cfg: dict) -> np.ndarray:
    prefix = "train" if split == "train" else "validation"
    return data.anchors(
        split,
        cfg["input_length"],
        cfg["output_length"],
        stride=int(cfg[f"{prefix}_stride"]),
        limit=cfg[f"{prefix}_windows"],
    )


def write_history(path: Path, history: list[dict]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cpiri_pilot.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true", help="Resume last completed epoch if available")
    args = parser.parse_args()
    cfg = normalized_config(json.loads(args.config.read_text()))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    root = Path(__file__).resolve().parents[1]
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        existing_cfg = normalized_config(json.loads((out / "config.json").read_text()))
        if not args.resume or existing_cfg != cfg:
            raise ValueError("Existing run: use --resume with the identical config, or a new run directory")
    else:
        write_json(out / "config.json", cfg)
    print(f"RUN_DIRECTORY={out}", flush=True)
    write_json(out / "status.json", {"state": "running", "stage": "initializing", "scope": cfg["stage"]})
    original_cwd = Path.cwd()
    try:
        torch.set_num_threads(4)
        torch.manual_seed(cfg["seed"])
        data = load_data(root)
        write_json(out / "data_audit.json", audit(data))
        train = selected_anchors(data, "train", cfg)
        validation = selected_anchors(data, "validation", cfg)
        if not len(train) or not len(validation):
            raise ValueError("No windows available")
        np.savez(out / "window_anchors.npz", train=train, validation=validation)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(root / "CPiRi"))
        os.chdir(root / "CPiRi")
        from baselines.CPiRi.arch import CPiRi
        import transformers

        model = CPiRi(input_len=cfg["input_length"], input_dim=1,
                      output_len=cfg["output_length"]).to(args.device)
        if any(p.requires_grad for p in model.model.parameters()):
            raise RuntimeError("Pretrained backbone unexpectedly trainable at initialization")
        finetune_epoch = cfg["finetune_backbone_epoch"]
        optimized_parameters = model.parameters() if finetune_epoch is not None else model.spital_att.parameters()
        optimizer = torch.optim.Adam(optimized_parameters, lr=cfg["learning_rate"],
                                     weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=cfg["scheduler_milestones"], gamma=cfg["scheduler_gamma"])
        with (root / "CPiRi/baselines/Sundial/ckpt/model.safetensors").open("rb") as handle:
            weight_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        amp_enabled = args.device == "cuda" and cfg["precision"] in ("float16", "bfloat16")
        amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(
            cfg["precision"], torch.float32)

        def amp_context():
            return torch.amp.autocast(device_type=args.device, dtype=amp_dtype, enabled=amp_enabled)

        scaler = torch.amp.GradScaler(
            "cuda", enabled=amp_enabled and cfg["precision"] == "float16")
        provenance = {"stage": cfg["stage"], "python": sys.version, "torch": torch.__version__,
                      "transformers": transformers.__version__, "platform": platform.platform(),
                      "device": args.device, "precision": cfg["precision"], "amp_enabled": amp_enabled,
                      "train_windows": len(train),
                      "validation_windows": len(validation), "test_accessed": False,
                      "forecast_target": "speed only", "evaluation_flow_samples": 20,
                      "initial_backbone_sha256": weight_hash,
                      "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "normalization": {"mean": data.mean, "std": data.std, "fit_on": "training"},
                      "coverage": {"train_stride": cfg["train_stride"],
                                   "validation_stride": cfg["validation_stride"],
                                   "train_limit": cfg["train_windows"],
                                   "validation_limit": cfg["validation_windows"]},
                      "finetune_backbone_epoch": finetune_epoch,
                      "limitations": cfg.get("limitations", "One model seed; no graph repair result in this training stage")}
        if args.device == "cuda":
            provenance["gpu"] = torch.cuda.get_device_name(0)
        best = float("inf")
        start_epoch = 1
        history = []
        if args.resume and (out / "last.pt").exists():
            # Only load the checkpoint generated by this run, never an untrusted upload.
            checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
            if (normalized_config(checkpoint["config"]) != cfg or
                    checkpoint["backbone_sha256"] != weight_hash):
                raise ValueError("Checkpoint/config/backbone mismatch")
            if "model_state" in checkpoint:
                model.load_state_dict(checkpoint["model_state"])
            else:
                model.spital_att.load_state_dict(checkpoint["spatial_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            if "scaler_state" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state"])
            restore_rng(checkpoint["rng_state"])
            start_epoch = checkpoint["epoch"] + 1
            best = checkpoint["best_validation_mae"]
            history = checkpoint["history"]
            print(f"Resuming from epoch {start_epoch}", flush=True)
        write_json(out / "provenance.json", provenance)
        if start_epoch == 1:
            if not (out / "untrained_spatial.pt").exists():
                save_checkpoint(out / "untrained_spatial.pt", {
                    "spatial_state": model.spital_att.state_dict(), "seed": cfg["seed"],
                    "backbone_sha256": weight_hash, "kind": "untrained spatial control"})
            print("Evaluating the untrained spatial control on validation windows...", flush=True)
            initial = evaluate(model, data, validation, cfg, args.device, amp_context)
            write_json(out / "initial_validation.json", initial)
            print("INITIAL_VALIDATION=" + json.dumps(initial), flush=True)
        validated_history = [row for row in history
                             if row.get("validation_mae") not in (None, "")]
        best_epoch = (int(min(validated_history, key=lambda row: float(row["validation_mae"]))["epoch"])
                      if validated_history else 0)
        evaluations_without_improvement = 0
        stopped_early = False
        for epoch in range(start_epoch, cfg["epochs"] + 1):
            start = time.perf_counter()
            if finetune_epoch is not None and epoch >= finetune_epoch:
                model.model.requires_grad_(True)
            model.train()
            # Frozen-backbone dropout remains in train mode, matching the supplied
            # model.train() behavior. No cached/deterministic encoder shortcut.
            order = np.random.default_rng(cfg["seed"] + epoch).permutation(train)
            absolute = squared = 0.0
            count = 0
            batches = math.ceil(len(order) / cfg["batch_size"])
            lr = optimizer.param_groups[0]["lr"]
            for batch, offset in enumerate(range(0, len(order), cfg["batch_size"]), start=1):
                optimizer.zero_grad(set_to_none=True)
                a, s, n = model_batch(model, data, order[offset:offset + cfg["batch_size"]],
                                      cfg, args.device, training=True, amp_context=amp_context)
                loss = a / n
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                trainable = [p for p in model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"], error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                absolute += float(a.detach().item())
                squared += float(s.detach().item())
                count += n
                if batch == 1 or batch % cfg["log_every_batches"] == 0 or batch == batches:
                    print(f"Epoch {epoch}/{cfg['epochs']} batch {batch}/{batches} "
                          f"train_MAE={absolute / count:.4f}", flush=True)
            should_validate = epoch % cfg["validation_every"] == 0 or epoch == cfg["epochs"]
            val = None
            if should_validate:
                print(f"Epoch {epoch}: evaluating validation windows...", flush=True)
                val = evaluate(model, data, validation, cfg, args.device, amp_context)
            scheduler.step()
            row = {"epoch": epoch, "learning_rate": lr, "train_mae": absolute / count,
                   "train_rmse": math.sqrt(squared / count),
                   "validation_mae": None if val is None else val["mae"],
                   "validation_rmse": None if val is None else val["rmse"],
                   "backbone_trainable": bool(any(p.requires_grad for p in model.model.parameters())),
                   "seconds": time.perf_counter() - start}
            history.append(row)
            improved = val is not None and val["mae"] < best - cfg["early_stopping_min_delta"]
            model_is_finetuned = bool(any(p.requires_grad for p in model.model.parameters()))
            state_key = "model_state" if model_is_finetuned else "spatial_state"
            state_value = model.state_dict() if model_is_finetuned else model.spital_att.state_dict()
            if improved:
                best = val["mae"]
                best_epoch = epoch
                evaluations_without_improvement = 0
                save_checkpoint(out / "best_model.pt", {"epoch": epoch, state_key: state_value,
                    "config": cfg, "backbone_sha256": weight_hash, "validation": val,
                    "backbone_finetuned": model_is_finetuned})
            elif val is not None:
                evaluations_without_improvement += 1
            if epoch % cfg["checkpoint_every"] == 0 or epoch == cfg["epochs"]:
                save_checkpoint(out / "last.pt", {"epoch": epoch, state_key: state_value,
                    "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(), "rng_state": rng_state(),
                    "best_validation_mae": best, "history": history, "config": cfg,
                    "backbone_sha256": weight_hash, "backbone_finetuned": model_is_finetuned})
            write_history(out / "training_history.csv", history)
            write_json(out / "status.json", {"state": "running", "completed_epoch": epoch,
                                             "best_validation_mae": None if math.isinf(best) else best,
                                             "best_epoch": best_epoch,
                                             "scope": cfg["stage"], "test_accessed": False})
            print("EPOCH_RESULT=" + json.dumps(row), flush=True)
            patience = cfg["early_stopping_patience"]
            if val is not None and patience is not None and evaluations_without_improvement >= patience:
                stopped_early = True
                print(f"Early stopping after {evaluations_without_improvement} validation checks without improvement", flush=True)
                break
        if history:
            write_history(out / "training_history.csv", history)
        completed_epoch = int(history[-1]["epoch"]) if history else 0
        write_json(out / "status.json", {"state": "complete", "completed_epoch": completed_epoch,
                  "best_validation_mae": None if math.isinf(best) else best, "best_epoch": best_epoch,
                  "stopped_early": stopped_early, "scope": cfg["stage"], "test_accessed": False})
        print(f"TRAINING_COMPLETE={out}", flush=True)
    except Exception as error:
        write_json(out / "status.json", {"state": "failed", "error": repr(error),
                  "resume": "rerun identical command with --resume; resumes last completed epoch"})
        raise
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
