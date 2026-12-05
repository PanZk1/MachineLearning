"""Check attention-vs-graph evidence using training windows and validation graphs.

No test-corruption seeds or test-time windows are used. Metrics on these
validation graphs are exploratory/calibration results, not held-out accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .attention import capture_spatial_attention
from .baselines import aggregate, build_cases, select_scores, validation_quality, write_csv
from .data import load_data
from .graphs import candidate_labels
from .metrics import ranking_metrics
from .scores import correlation_scores, geographic_distances, percentile_ranks
from .train_cpiri import write_json


def extract_ranks(model, data, anchors, length, horizon, device, label):
    ranks = []
    model.eval()
    with torch.no_grad(), capture_spatial_attention(model.spital_att) as captured:
        for index, anchor in enumerate(anchors):
            x, _ = data.windows(np.asarray([anchor]), length, horizon, features=(0,))
            history = torch.from_numpy(x).to(device)
            # Keep node order exactly equal to the audited graph/data order.
            temporal_input = history[0, :, :, 0].T.contiguous()
            features = model.model.model(temporal_input, use_cache=False).last_hidden_state[:, -1, :]
            captured.clear()
            model.spital_att(features.unsqueeze(0))
            if len(captured) != len(model.spital_att.layers):
                raise RuntimeError("Not all spatial layers were captured")
            attention = torch.stack([item.mean(dim=1)[0] for item in captured]).mean(dim=0).numpy()
            if not np.isfinite(attention).all() or not np.allclose(attention.sum(axis=1), 1, atol=1e-4):
                raise RuntimeError("Invalid attention probabilities")
            ranks.append(percentile_ranks(attention))
            if index == 0 or (index + 1) % 32 == 0 or index + 1 == len(anchors):
                print(f"{label}: attention windows {index + 1}/{len(anchors)}", flush=True)
    return np.stack(ranks)


def choose_orientation(score, cases):
    options = [(validation_quality(score, cases), False),
               (validation_quality(score.T, cases), True)]
    # Prefer untransposed on an exact tie.
    quality, transpose = max(options, key=lambda item: (item[0], not item[1]))
    return (score.T.copy() if transpose else score.copy()), {
        "transpose": transpose, "validation_macro_ap": quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cpiri_attention_validation.json"))
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads(args.config.read_text())
    training_run = args.training_run.resolve()
    out = args.run_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty diagnostic run directory; do not overwrite previous results")
    out.mkdir(parents=True, exist_ok=True)
    original_cwd = Path.cwd()
    write_json(out / "config.json", cfg)
    write_json(out / "status.json", {"state": "running", "scope": cfg["stage"]})
    try:
        torch.set_num_threads(4)
        torch.manual_seed(cfg["score_seed"])
        data = load_data(root)
        # These are checkpoints produced by our own trainer, not arbitrary
        # third-party pickle uploads. New runs use best_model.pt; retain the
        # old pilot name for reproducibility of the already completed run.
        trained_path = training_run / "best_model.pt"
        if not trained_path.exists():
            trained_path = training_run / "best_spatial.pt"
        trained = torch.load(trained_path, map_location="cpu", weights_only=True)
        control = torch.load(training_run / "untrained_spatial.pt", map_location="cpu", weights_only=True)
        train_cfg = trained["config"]
        length, horizon = train_cfg["input_length"], train_cfg["output_length"]
        with (root / "CPiRi/baselines/Sundial/ckpt/model.safetensors").open("rb") as handle:
            weight_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        if trained["backbone_sha256"] != weight_hash or control["backbone_sha256"] != weight_hash:
            raise ValueError("Checkpoint/backbone mismatch")
        anchors = data.anchors("train", length, horizon, limit=cfg["attention_windows"])
        np.save(out / "attention_training_anchors.npy", anchors)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(root / "CPiRi"))
        os.chdir(root / "CPiRi")
        from baselines.CPiRi.arch import CPiRi
        import transformers

        model = CPiRi(input_len=length, input_dim=1, output_len=horizon).to(args.device)
        if "model_state" in trained:
            model.load_state_dict(trained["model_state"])
        else:
            model.spital_att.load_state_dict(trained["spatial_state"])
        trained_ranks = extract_ranks(model, data, anchors, length, horizon, args.device, "Trained")
        # A full-finetuning run changes the temporal backbone.  Build a fresh
        # pretrained model for the untrained control rather than accidentally
        # pairing its spatial weights with the finetuned backbone.
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
        control_model = CPiRi(input_len=length, input_dim=1, output_len=horizon).to(args.device)
        control_model.spital_att.load_state_dict(control["spatial_state"])
        control_ranks = extract_ranks(control_model, data, anchors, length, horizon,
                                      args.device, "Untrained control")
        np.savez_compressed(out / "attention_ranks.npz", trained=trained_ranks, untrained=control_ranks)
        distance = geographic_distances(data.coordinates)
        print("Computing training-only correlation baselines...", flush=True)
        with threadpool_limits(limits=4):
            raw = correlation_scores(data.values[:data.train_end, :, 0], cfg["max_lag"],
                                     cfg["window_length"], cfg["window_stride"])
        raw.update(random=np.random.default_rng(cfg["score_seed"]).random(data.adjacency.shape),
                   geographic=-distance)
        cases = build_cases(data.adjacency, distance, cfg, "validation")
        selected, settings = select_scores(raw, cases, cfg)
        mean = trained_ranks.mean(axis=0)
        std = trained_ranks.std(axis=0)
        score, choice = choose_orientation(mean, cases)
        selected["cpiri_mean"] = score
        settings["cpiri_mean"] = {**choice, "lambda": 0.0}
        selected["cpiri_untrained"], settings["cpiri_untrained"] = choose_orientation(
            control_ranks.mean(axis=0), cases)
        # Freeze orientation across mean/stability comparisons, so the stability
        # ablation cannot secretly benefit from a different edge-direction choice.
        candidates = []
        for weight in cfg["lambda_grid"]:
            score = mean - weight * std
            if choice["transpose"]:
                score = score.T.copy()
            candidates.append((validation_quality(score, cases), -weight, weight, score))
        quality, _, weight, score = max(candidates, key=lambda item: item[:2])
        selected["cpiri_stability"] = score
        settings["cpiri_stability"] = {"lambda": weight, "transpose": choice["transpose"],
                                        "validation_macro_ap": quality}
        write_json(out / "validation_selected.json", settings)
        rows = []
        for case in cases:
            for task in ("missing", "spurious"):
                pool, labels = candidate_labels(case, task)
                for name, score in selected.items():
                    signed = score[pool] if task == "missing" else -score[pool]
                    rows.append({"method": name, "task": task, **case.metadata,
                                 **ranking_metrics(labels, signed, cfg["precision_k"])})
        write_csv(out / "validation_detection.csv", rows)
        summary = aggregate(rows)
        write_csv(out / "validation_summary.csv", summary)
        np.savez_compressed(out / "selected_relationship_scores.npz", **selected)
        brief = {"scope": "Exploratory validation only; not held-out test performance",
                 "trained_checkpoint_epoch": trained["epoch"],
                 "selected_lambda": weight, "selected_transpose": choice["transpose"],
                 "validation_auprc_ap": {}}
        for row in summary:
            if row["method"] in ("random", "pearson", "cpiri_mean", "cpiri_stability", "cpiri_untrained"):
                key = f"{row['strategy']} / {row['task']}"
                brief["validation_auprc_ap"].setdefault(key, {})[row["method"]] = round(row["auprc_ap_mean"], 6)
        write_json(out / "brief.json", brief)
        write_json(out / "provenance.json", {"training_run": str(training_run),
            "training_stage": train_cfg["stage"], "backbone_sha256": weight_hash,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": args.device, "rank_windows": len(anchors), "windows_split": "train",
            "attention_layers": "all four spatial layers", "head_aggregation": "mean before ranks",
            "diagonal": "excluded before within-row percentile ranking",
            "validation_used_for_orientation_and_lambda": True,
            "test_corruptions_used": False, "test_time_windows_used": False})
        write_json(out / "status.json", {"state": "complete", "scope": cfg["stage"], "test_accessed": False})
        print("DIAGNOSTIC_SUMMARY=" + json.dumps(brief), flush=True)
        print(f"DIAGNOSTIC_COMPLETE={out}", flush=True)
    except Exception as error:
        write_json(out / "status.json", {"state": "failed", "error": repr(error)})
        raise
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
