"""Validation-only pilot: counterfactually rerank structural repair candidates.

The structural ranker proposes a compact candidate set. Random edit subsets are
evaluated using a frozen DCRNN on one half of the validation time windows. Ridge
regression estimates each edit's marginal forecast benefit. Candidate prior and
forecast benefit are combined, then evaluated on disjoint validation windows.
Injected edge labels are diagnostics only and never enter fitting or ranking.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE
SOURCE = ROOT / "resources/attention"
GRAPH_RUN = ROOT / "resources/protocol"
RUN = BASE / "results/37_structural_counterfactual_pilot"
HORIZONS = (15, 30, 60)
SEED = 6201
STRATEGY = "distance_matched"
M_PER_TASK = 320
INTERVENTIONS = 64
INCLUSION_PROBABILITY = 0.15
GAMMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
BUDGETS = (80, 120, 160)
REMOVE_BUDGETS = None
ADD_BUDGETS = None
RANKER_KIND = "structural"
ITERATIVE_SHORTLIST = False
UNCERTAINTY_PENALTY = 1.0
sys.path.insert(0, str(ROOT))

from graph_repair.baselines import build_cases  # noqa: E402
from graph_repair.data import load_data  # noqa: E402
from graph_repair.dcrnn import AcceleratedDCRNN, official_windows  # noqa: E402
from graph_repair.graphs import corrupt, off_diagonal  # noqa: E402
from graph_repair.metrics import forecast_metrics  # noqa: E402
from graph_repair.scores import geographic_distances  # noqa: E402
from graph_repair.structural_repair import (  # noqa: E402
    fit_cpiri_structural_ranker_ensemble,
    fit_cpiri_structural_ranker,
    fit_cpiri_structural_ranker_v2,
    fit_rankers,
    iterative_repair,
)


def standardize(x: np.ndarray) -> np.ndarray:
    scale = float(x.std())
    return (x - x.mean()) / (scale if scale > 1e-12 else 1.0)


class Evaluator:
    def __init__(self, x, y, mean, std, model):
        self.x, self.y, self.mean, self.std, self.model = x, y, mean, std, model
        self.cache = {}

    def measure(self, adjacency: np.ndarray) -> float:
        key = hashlib.sha256(adjacency.tobytes()).hexdigest()
        if key not in self.cache:
            terms = self.model.prepare(adjacency)
            prediction = self.model.predict(self.x, terms) * self.std + self.mean
            values = [
                forecast_metrics(prediction[:, h // 5 - 1], self.y[:, h // 5 - 1])["mae"]
                for h in HORIZONS
            ]
            self.cache[key] = float(np.mean(values))
        return self.cache[key]


def apply_edits(corrupted: np.ndarray, coordinates: np.ndarray,
                operations: np.ndarray, selected: np.ndarray) -> np.ndarray:
    graph = corrupted.copy()
    chosen = np.flatnonzero(selected)
    remove = chosen[operations[chosen] == 0]
    add = chosen[operations[chosen] == 1]
    if len(remove):
        pairs = coordinates[remove]
        graph[tuple(pairs.T)] = 0
    eligible = off_diagonal(len(graph))
    global_weights = corrupted[(corrupted > 0) & eligible]
    fallback = float(np.median(global_weights))
    for index in add:
        i, j = coordinates[index]
        incident = np.zeros_like(eligible)
        incident[i, :] = incident[:, i] = True
        incident[j, :] = incident[:, j] = True
        weights = corrupted[incident & eligible & (corrupted > 0)]
        graph[i, j] = float(np.median(weights)) if len(weights) else fallback
    return graph


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=False)
    data = load_data(ROOT)
    distance = geographic_distances(data.coordinates)
    cfg = json.loads((GRAPH_RUN / "config.json").read_text())
    with np.load(SOURCE / "selected_relationship_scores.npz") as arrays:
        selected_scores = {name: arrays[name] for name in arrays.files}
    fit_cases = build_cases(data.adjacency, distance, cfg, "fit")
    if RANKER_KIND == "cpiri_uncertainty_v4":
        ranker, _ = fit_cpiri_structural_ranker_ensemble(
            selected_scores, fit_cases, ensemble_size=5
        )
        ranker.uncertainty_penalty = UNCERTAINTY_PENALTY
    elif RANKER_KIND == "cpiri_structural_v2":
        ranker, _ = fit_cpiri_structural_ranker_v2(selected_scores, fit_cases)
    elif RANKER_KIND == "cpiri_structural":
        ranker, _ = fit_cpiri_structural_ranker(selected_scores, fit_cases)
    elif RANKER_KIND == "structural":
        rankers, _ = fit_rankers(selected_scores, fit_cases)
        ranker = rankers["structural_ranker"]
    else:
        raise ValueError(RANKER_KIND)

    case = corrupt(data.adjacency, distance, 0.1, SEED, STRATEGY, "mixed")
    if ITERATIVE_SHORTLIST:
        _, proposed = iterative_repair(
            case.adjacency, ranker, M_PER_TASK, M_PER_TASK, batch_size=10
        )
        remove_edits = [edit for edit in proposed if edit["operation"] == "remove"]
        add_edits = [edit for edit in proposed if edit["operation"] == "add"]
        coordinates = np.asarray(
            [[edit["source"], edit["target"]] for edit in remove_edits + add_edits], int
        )
        operations = np.concatenate((np.zeros(len(remove_edits), int),
                                     np.ones(len(add_edits), int)))
        prior = np.asarray([-edit["score"] for edit in remove_edits] +
                           [edit["score"] for edit in add_edits])
        truth = np.concatenate((case.spurious[tuple(coordinates[:len(remove_edits)].T)],
                                case.missing[tuple(coordinates[len(remove_edits):].T)]))
    else:
        score = ranker(case.adjacency)
        eligible = off_diagonal(len(score))
        present = (case.adjacency > 0) & eligible
        absent = (case.adjacency == 0) & eligible
        remove_all = np.argwhere(present)
        add_all = np.argwhere(absent)
        remove_prior_all = -score[present]
        add_prior_all = score[absent]
        remove_order = np.argsort(-remove_prior_all)[:M_PER_TASK]
        add_order = np.argsort(-add_prior_all)[:M_PER_TASK]
        coordinates = np.concatenate((remove_all[remove_order], add_all[add_order]))
        operations = np.concatenate((np.zeros(M_PER_TASK, int), np.ones(M_PER_TASK, int)))
        prior = np.concatenate((remove_prior_all[remove_order], add_prior_all[add_order]))
        truth = np.concatenate((case.spurious[tuple(remove_all[remove_order].T)],
                                case.missing[tuple(add_all[add_order].T)])).astype(bool)

    x, y, _, mean, std = official_windows(ROOT, data.sensor_ids, 64, split="validation")
    model = AcceleratedDCRNN(ROOT / "outputs/models/dcrnn_metr_la_official.npz", "cpu")
    screen = Evaluator(x[::2], y[::2], mean, std, model)
    holdout = Evaluator(x[1::2], y[1::2], mean, std, model)
    baseline = holdout.measure(case.adjacency)
    clean = holdout.measure(data.adjacency)

    rng = np.random.default_rng(8701)
    design = rng.random((INTERVENTIONS, len(coordinates))) < INCLUSION_PROBABILITY
    for row in range(INTERVENTIONS):
        if not design[row].any():
            design[row, rng.integers(len(coordinates))] = True
    for column in np.where(design.sum(axis=0) == 0)[0]:
        design[rng.integers(INTERVENTIONS), column] = True
    losses = []
    intervention_rows = []
    for index, chosen in enumerate(design):
        graph = apply_edits(case.adjacency, coordinates, operations, chosen)
        loss = screen.measure(graph)
        losses.append(loss)
        intervention_rows.append({"intervention": index, "edits": int(chosen.sum()),
                                  "screen_mae": loss})
        if (index + 1) % 8 == 0:
            print("screened", index + 1, "/", INTERVENTIONS, flush=True)

    ridge = RidgeCV(alphas=np.logspace(-3, 4, 16), fit_intercept=True)
    ridge.fit(design.astype(float), np.asarray(losses))
    benefit = -ridge.coef_
    result_rows = []
    for gamma in GAMMAS:
        combined = np.empty_like(benefit)
        for start in (0, M_PER_TASK):
            stop = start + M_PER_TASK
            combined[start:stop] = (standardize(benefit[start:stop]) +
                                    gamma * standardize(prior[start:stop]))
        remove_rank = np.argsort(-combined[:M_PER_TASK])
        add_rank = np.argsort(-combined[M_PER_TASK:]) + M_PER_TASK
        for remove_budget in (REMOVE_BUDGETS or BUDGETS):
            for add_budget in (ADD_BUDGETS or BUDGETS):
                chosen = np.zeros(len(coordinates), bool)
                chosen[remove_rank[:remove_budget]] = True
                chosen[add_rank[:add_budget]] = True
                graph = apply_edits(case.adjacency, coordinates, operations, chosen)
                loss = holdout.measure(graph)
                selected_truth = truth[chosen]
                true_remove = int(truth[remove_rank[:remove_budget]].sum())
                true_add = int(truth[add_rank[:add_budget]].sum())
                edits = remove_budget + add_budget
                true_edits = int(selected_truth.sum())
                result_rows.append({
                    "method": "structural_counterfactual", "gamma": gamma,
                    "remove_budget": remove_budget, "add_budget": add_budget,
                    "precision": true_edits / edits,
                    "remove_precision": true_remove / remove_budget,
                    "add_precision": true_add / add_budget,
                    "net_errors_corrected": 2 * true_edits - edits,
                    "clean_holdout_mae": clean, "corrupted_holdout_mae": baseline,
                    "repaired_holdout_mae": loss,
                    "gap_recovered": (baseline - loss) / (baseline - clean),
                })

    # Structural-only controls over the identical shortlist and budget grid.
    remove_rank = np.argsort(-prior[:M_PER_TASK])
    add_rank = np.argsort(-prior[M_PER_TASK:]) + M_PER_TASK
    for remove_budget in (REMOVE_BUDGETS or BUDGETS):
        for add_budget in (ADD_BUDGETS or BUDGETS):
            chosen = np.zeros(len(coordinates), bool)
            chosen[remove_rank[:remove_budget]] = True
            chosen[add_rank[:add_budget]] = True
            graph = apply_edits(case.adjacency, coordinates, operations, chosen)
            loss = holdout.measure(graph)
            true_remove = int(truth[remove_rank[:remove_budget]].sum())
            true_add = int(truth[add_rank[:add_budget]].sum())
            edits = remove_budget + add_budget
            true_edits = true_remove + true_add
            result_rows.append({
                "method": "structural_only", "gamma": np.nan,
                "remove_budget": remove_budget, "add_budget": add_budget,
                "precision": true_edits / edits,
                "remove_precision": true_remove / remove_budget,
                "add_precision": true_add / add_budget,
                "net_errors_corrected": 2 * true_edits - edits,
                "clean_holdout_mae": clean, "corrupted_holdout_mae": baseline,
                "repaired_holdout_mae": loss,
                "gap_recovered": (baseline - loss) / (baseline - clean),
            })

    results = pd.DataFrame(result_rows).sort_values("repaired_holdout_mae")
    results.to_csv(RUN / "grid.csv", index=False)
    pd.DataFrame(intervention_rows).to_csv(RUN / "interventions.csv", index=False)
    (RUN / "protocol.json").write_text(json.dumps({
        "scope": "validation-only pilot; no held-out graph or test-time result",
        "ranker_kind": RANKER_KIND,
        "iterative_shortlist": ITERATIVE_SHORTLIST,
        "uncertainty_penalty": UNCERTAINTY_PENALTY,
        "graph_seed": SEED, "strategy": STRATEGY,
        "screening_validation_windows": 32,
        "holdout_validation_windows": 32,
        "shortlist_per_task": M_PER_TASK,
        "random_interventions": INTERVENTIONS,
        "inclusion_probability": INCLUSION_PROBABILITY,
        "ridge_alpha": float(ridge.alpha_),
        "injected_labels_used_for_fitting_or_ranking": False,
        "injected_labels_used_for_diagnostic_reporting": True,
    }, indent=2))
    print(results.head(12).to_string(index=False), flush=True)
    print("COMPLETE=", RUN, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
