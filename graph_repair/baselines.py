"""Run independent train/validation/test graph detection baselines.

Usage: python -m graph_repair.baselines --config configs/baselines_mac.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .data import load_data, audit
from .graphs import Corruption, corrupt, candidate_labels, repair
from .metrics import ranking_metrics
from .scores import geographic_distances, correlation_scores


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_cases(reference: np.ndarray, distance: np.ndarray, cfg: dict,
                split: str) -> list[Corruption]:
    return [corrupt(reference, distance, rate, seed, strategy, mode)
            for strategy in cfg["strategies"] for mode in cfg["modes"]
            for rate in cfg["rates"] for seed in cfg[f"{split}_seeds"]]


def validation_quality(score: np.ndarray, cases: list[Corruption]) -> float:
    from sklearn.metrics import average_precision_score

    values = []
    for case in cases:
        for task in ("missing", "spurious"):
            pool, labels = candidate_labels(case, task)
            if labels.any():
                signed_score = score[pool] if task == "missing" else -score[pool]
                values.append(average_precision_score(labels, signed_score))
    return float(np.mean(values))


def select_scores(raw: dict, cases: list[Corruption], cfg: dict) -> tuple[dict, dict]:
    selected = {}
    settings = {}
    for name in ("random", "geographic", "pearson", "lagged_correlation", "window_pearson"):
        options = []
        for weight in cfg["lambda_grid"] if name == "window_pearson" else [0.0]:
            base = (raw["window_pearson_mean"] - weight * raw["window_pearson_std"]
                    if name == "window_pearson" else raw[name])
            # Directed orientation is validation-selected, never test-selected.
            for transpose in ([False, True] if name in ("lagged_correlation", "window_pearson") else [False]):
                score = base.T.copy() if transpose else base.copy()
                options.append((validation_quality(score, cases), -weight, not transpose, score, weight, transpose))
        best = max(options, key=lambda item: item[:3])
        selected[name] = best[3]
        settings[name] = {"lambda": best[4], "transpose": best[5], "validation_macro_ap": best[0]}
        print(f"Selected {name}: {settings[name]}", flush=True)
    return selected, settings


def condition_key(case: Corruption) -> str:
    m = case.metadata
    return f"{m['strategy']}__{m['mode']}__{m['rate']}"


def select_budgets(score, cases: list[Corruption], grid: list[int]) -> dict:
    """Select budgets using validation-only edit gain, not test error counts.

    Conditions are benchmark strata known to the experiment. Deployment with an
    unknown corruption rate is outside this calibrated benchmark protocol.
    """
    groups = defaultdict(list)
    for case in cases:
        matrix = score(case.adjacency) if callable(score) else score
        groups[condition_key(case)].append((case, matrix))
    result = {}
    for key, members in groups.items():
        chosen = {}
        for task, field in (("spurious", "remove"), ("missing", "add")):
            gains = []
            for budget in grid:
                case_gains = []
                for case, matrix in members:
                    pool, labels = candidate_labels(case, task)
                    signed = -matrix[pool] if task == "spurious" else matrix[pool]
                    # For scoring ties use the same deterministic, label-free ordering
                    # as repair() rather than choosing a favorable ground-truth order.
                    eligible = (case.adjacency > 0) & ~np.eye(len(matrix), dtype=bool)
                    tie_rng = np.random.default_rng(271828)
                    tie = tie_rng.random(int(eligible.sum()))
                    if task == "missing":
                        tie = tie_rng.random(len(labels))
                    order = np.lexsort((tie, -signed))
                    k = min(budget, len(labels))
                    case_gains.append(int(labels[order[:k]].sum()) * 2 - k)
                gains.append((float(np.mean(case_gains)), -budget, budget))
            chosen[field] = max(gains)[2]
        result[key] = chosen
    return result


def aggregate(rows: list[dict]) -> list[dict]:
    dimensions = ("method", "task", "strategy", "mode", "rate")
    columns = ("auprc_ap", "auprc_trapezoid", "roc_auc", "precision_at_k", "prevalence")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[x] for x in dimensions)].append(row)
    result = []
    for key, members in groups.items():
        summary = dict(zip(dimensions, key))
        summary["graph_seeds"] = len(members)
        for col in columns:
            values = np.asarray([row[col] for row in members])
            summary[f"{col}_mean"] = float(values.mean())
            summary[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        result.append(summary)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baselines_mac.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads(args.config.read_text())
    if set(cfg["validation_seeds"]) & set(cfg["test_seeds"]):
        raise ValueError("Validation and test graph seeds must not overlap")
    run_id = datetime.now(timezone.utc).strftime("baselines_%Y%m%dT%H%M%S_%fZ")
    output = root / cfg["output_directory"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "graphs").mkdir()
    start = time.perf_counter()
    write_json(output / "config.json", cfg)
    write_json(output / "status.json", {"state": "running", "stage": "loading data"})
    print(f"RUN_DIRECTORY={output}", flush=True)
    try:
        data = load_data(root)
        write_json(output / "data_audit.json", audit(data))
        distance = geographic_distances(data.coordinates)
        print("Computing scores from training observations only", flush=True)
        raw = correlation_scores(data.values[:data.train_end, :, 0], cfg["max_lag"],
                                 cfg["window_length"], cfg["window_stride"])
        raw["random"] = np.random.default_rng(cfg["score_seed"]).random(data.adjacency.shape).astype(np.float32)
        raw["geographic"] = -distance.astype(np.float32)
        np.savez_compressed(output / "training_scores.npz", **raw)
        validation = build_cases(data.adjacency, distance, cfg, "validation")
        selected, settings = select_scores(raw, validation, cfg)
        budgets = {name: select_budgets(score, validation, cfg["repair_budget_grid"])
                   for name, score in selected.items()}
        # Persist and freeze every selection BEFORE constructing/evaluating test cases.
        write_json(output / "validation_selected.json", {"scores": settings, "budgets": budgets})
        code_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((root / "graph_repair").glob("*.py"))}
        write_json(output / "provenance.json", {"python": sys.version, "platform": platform.platform(),
                   "source_hashes": code_hashes, "training_only_scores": True,
                   "selection_split": "validation graph seeds", "primary_auprc": "average precision (step area)",
                   "precision_k": cfg["precision_k"], "forecast_models_evaluated": False,
                   "budget_calibration": "separate known benchmark conditions, selected on validation only"})
        test = build_cases(data.adjacency, distance, cfg, "test")
        np.savez_compressed(output / "reference_for_evaluation_only.npz", adjacency=data.adjacency)
        rows, repair_rows = [], []
        for number, case in enumerate(test):
            stem = f"{condition_key(case)}__seed{case.metadata['seed']}"
            np.savez_compressed(output / "graphs" / f"{stem}.npz", corrupted=case.adjacency,
                                missing_labels=case.missing, spurious_labels=case.spurious)
            for name, score in selected.items():
                for task in ("missing", "spurious"):
                    pool, labels = candidate_labels(case, task)
                    if not labels.any():
                        continue
                    signed = score[pool] if task == "missing" else -score[pool]
                    row = {"method": name, "task": task, **case.metadata,
                           **ranking_metrics(labels, signed, cfg["precision_k"])}
                    rows.append(row)
                budget = budgets[name][condition_key(case)]
                repaired, edits = repair(case.adjacency, score, budget["remove"], budget["add"])
                offdiag = ~np.eye(len(score), dtype=bool)
                before = np.count_nonzero(((case.adjacency > 0) != (data.adjacency > 0)) & offdiag)
                after = np.count_nonzero(((repaired > 0) != (data.adjacency > 0)) & offdiag)
                repair_rows.append({"method": name, **case.metadata, "remove_budget": budget["remove"],
                                    "add_budget": budget["add"], "errors_before": int(before),
                                    "errors_after": int(after), "net_errors_corrected": int(before - after)})
                if case.metadata["mode"] == "mixed":
                    np.savez_compressed(output / "graphs" / f"{stem}__{name}__repair.npz", adjacency=repaired)
                    write_csv(output / "graphs" / f"{stem}__{name}__edits.csv", edits)
            if number % 10 == 0:
                print(f"Test cases {number + 1}/{len(test)}", flush=True)
        write_csv(output / "detection_metrics.csv", rows)
        write_csv(output / "detection_summary.csv", aggregate(rows))
        write_csv(output / "repair_metrics.csv", repair_rows)
        write_json(output / "status.json", {"state": "complete", "scope": "baselines only",
                   "forecast_models_evaluated": False, "seconds": time.perf_counter() - start,
                   "detection_rows": len(rows), "repair_rows": len(repair_rows)})
        print(f"COMPLETE={output}", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error": repr(error),
                   "seconds": time.perf_counter() - start})
        raise


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()

