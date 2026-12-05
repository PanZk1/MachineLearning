"""Evaluate frozen attention scores on fresh corruptions of the METR-LA graph."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import aggregate, build_cases, condition_key, select_budgets, write_csv, write_json
from .data import audit, load_data
from .graphs import candidate_labels, off_diagonal, repair
from .metrics import ranking_metrics
from .scores import geographic_distances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-protocol", type=Path,
                        help="Override the graph conditions and fresh seeds, with an equal-budget control")
    parser.add_argument("--fusion", action="store_true", help="Evaluate validation-fitted rank fusion")
    parser.add_argument("--structure", action="store_true", help="Fit and evaluate synthetic-corruption rankers")
    args = parser.parse_args()
    source, out = args.validation_run.resolve(), args.run_dir.resolve()
    status = json.loads((source / "status.json").read_text())
    if status.get("state") != "complete" or status.get("test_accessed") is not False:
        raise ValueError("Expected a complete validation-only run")
    cfg = json.loads((source / "config.json").read_text())
    settings = json.loads((source / "validation_selected.json").read_text())
    # Reserve a fresh set beyond the seeds already used in the baseline study.
    cfg["test_seeds"] = [3001, 3002, 3003, 3004, 3005]
    cfg["repair_budget_grid"] = [0, 40, 80, 160, 320]
    if args.test_protocol:
        protocol = json.loads(args.test_protocol.read_text())
        for key in ("rates", "strategies", "modes", "test_seeds", "equal_budget_per_edit_type"):
            cfg[key] = protocol[key]
        for key in ("fit_seeds", "validation_seeds", "repair_budget_grid"):
            if key in protocol:
                cfg[key] = protocol[key]
    fixed_budget = cfg.get("equal_budget_per_edit_type", 0)
    if set(cfg["validation_seeds"]) & set(cfg["test_seeds"]):
        raise ValueError("Validation and test seeds overlap")
    with np.load(source / "selected_relationship_scores.npz", allow_pickle=False) as scores:
        selected = {name: scores[name] for name in scores.files}
    if set(selected) != set(settings) or not {"cpiri_mean", "cpiri_stability", "cpiri_untrained"} <= set(selected):
        raise ValueError("Scores do not match the frozen validation selection")

    data = load_data(Path(__file__).resolve().parents[1])
    eligible = off_diagonal(len(data.sensor_ids))
    if any(score.shape != data.adjacency.shape or not np.isfinite(score).all() for score in selected.values()):
        raise ValueError("Invalid score matrix")
    distance = geographic_distances(data.coordinates)
    validation = build_cases(data.adjacency, distance, cfg, "validation")
    if args.fusion:
        from .fusion import select_fusion

        fused_scores, fused_settings = select_fusion(selected, validation)
        selected.update(fused_scores)
        settings.update(fused_settings)
        cfg["fusion"] = True
        print(f"Validation fusion settings: {fused_settings}", flush=True)
    if args.structure:
        from .structural_repair import fit_rankers

        fit_seeds = set(cfg.get("fit_seeds", []))
        if not fit_seeds or fit_seeds & (set(cfg["validation_seeds"]) | set(cfg["test_seeds"])):
            raise ValueError("Structural fitting requires its own nonempty seed set")
        print("Fitting edge rankers on synthetic training graphs", flush=True)
        learned, learned_settings = fit_rankers(selected, build_cases(data.adjacency, distance, cfg, "fit"))
        selected.update(learned)
        settings.update(learned_settings)
        cfg["structure"] = True
    budgets = {name: select_budgets(score, validation, cfg["repair_budget_grid"])
               for name, score in selected.items()}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "validation_selected.json", {"scores": settings, "budgets": budgets})
    write_json(out / "data_audit.json", audit(data))
    write_json(out / "provenance.json", {
        "validation_run": str(source),
        "validation_provenance": json.loads((source / "provenance.json").read_text()),
        "scope": "Fresh corruption seeds on one reference graph with one pilot model seed",
        "primary_auprc": "average precision",
        "score_selection": (
            "Original matrices frozen. Fusion coefficients selected on validation graph seeds."
            if args.fusion else "Matrices and settings frozen in original validation run"
        ),
        "adaptive_budgets": "Selected separately for each known graph condition using validation seeds",
        "structural_ranker": (
            "Supervised on artificial corruptions of the same reference network. "
            "Inference uses only the supplied corrupted adjacency and precomputed traffic/geography features."
            if args.structure else None
        ),
        "equal_budget_control": (
            "Fixed number of edits per active corruption type. The benchmark mode is known "
            "to all methods. Individual test labels and realized error counts are hidden."
            if fixed_budget else None
        ),
        "forecast_models_evaluated": False,
    })

    test = build_cases(data.adjacency, distance, cfg, "test")
    rows, repair_rows, fixed_rows = [], [], []
    net_edits = defaultdict(list)
    clean = data.adjacency > 0
    (out / "graphs").mkdir()
    np.savez_compressed(out / "reference_for_evaluation_only.npz", adjacency=data.adjacency)
    for case in test:
        stem = f"{condition_key(case)}__seed{case.metadata['seed']}"
        np.savez_compressed(out / "graphs" / f"{stem}.npz", corrupted=case.adjacency,
                            missing_labels=case.missing, spurious_labels=case.spurious)
        before = int(np.count_nonzero(((case.adjacency > 0) != clean) & eligible))
        mode = case.metadata["mode"]
        for name, scorer in selected.items():
            score = scorer(case.adjacency) if callable(scorer) else scorer
            for task in ("missing", "spurious"):
                pool, labels = candidate_labels(case, task)
                if labels.any():
                    signed = score[pool] if task == "missing" else -score[pool]
                    rows.append({"method": name, "task": task, **case.metadata,
                                 **ranking_metrics(labels, signed, cfg["precision_k"])})
            budget = budgets[name][condition_key(case)]
            repaired, edits = repair(case.adjacency, score, budget["remove"], budget["add"])
            after = int(np.count_nonzero(((repaired > 0) != clean) & eligible))
            repair_rows.append({"method": name, **case.metadata, "remove_budget": budget["remove"],
                                "add_budget": budget["add"], "errors_before": before,
                                "errors_after": after, "net_errors_corrected": before - after})
            net_edits[(case.metadata["strategy"], name)].append(before - after)
            np.savez_compressed(out / "graphs" / f"{stem}__{name}__repair.npz", adjacency=repaired)
            write_csv(out / "graphs" / f"{stem}__{name}__edits.csv", edits)
            if fixed_budget:
                remove = fixed_budget if mode in ("add", "mixed") else 0
                add = fixed_budget if mode in ("delete", "mixed") else 0
                fixed, fixed_edits = repair(case.adjacency, score, remove, add)
                fixed_after = int(np.count_nonzero(((fixed > 0) != clean) & eligible))
                fixed_rows.append({"method": name, **case.metadata, "remove_budget": remove,
                                   "add_budget": add, "errors_before": before,
                                   "errors_after": fixed_after, "net_errors_corrected": before - fixed_after})
                np.savez_compressed(out / "graphs" / f"{stem}__{name}__equal_repair.npz", adjacency=fixed)
                write_csv(out / "graphs" / f"{stem}__{name}__equal_edits.csv", fixed_edits)
    summary = aggregate(rows)
    write_csv(out / "detection_metrics.csv", rows)
    write_csv(out / "detection_summary.csv", summary)
    write_csv(out / "repair_metrics.csv", repair_rows)
    write_csv(out / "equal_budget_repair_metrics.csv", fixed_rows)
    brief = {"test_seeds": cfg["test_seeds"], "test_auprc_ap": {}, "mean_net_errors_corrected": {}}
    for row in summary:
        key = f"{row['strategy']} / {row['task']}"
        if args.test_protocol:
            key = f"{row['rate']:.0%} / {row['mode']} / {key}"
        brief["test_auprc_ap"].setdefault(key, {})[row["method"]] = round(row["auprc_ap_mean"], 6)
    for (strategy, name), values in net_edits.items():
        brief["mean_net_errors_corrected"].setdefault(strategy, {})[name] = round(float(np.mean(values)), 2)
    write_json(out / "brief.json", brief)
    write_json(out / "status.json", {"state": "complete", "cases": len(test),
                                    "detection_rows": len(rows), "repair_rows": len(repair_rows),
                                    "equal_budget_repair_rows": len(fixed_rows)})
    print(f"TEST_COMPLETE={out}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
