"""Synthetic corruption belongs to the evaluator; repair has no reference labels."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Corruption:
    adjacency: np.ndarray
    missing: np.ndarray
    spurious: np.ndarray
    metadata: dict


def off_diagonal(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def corrupt(reference: np.ndarray, distances: np.ndarray, rate: float, seed: int,
            strategy: str = "random", mode: str = "mixed") -> Corruption:
    """rate counts edits relative to reference nonself edges, for BOTH edit types.

    Distance matching uses only straight-line distance bins. Road-network
    distances used to define the benchmark graph are never a repair input.
    """
    rng = np.random.default_rng(seed)
    n = len(reference)
    eligible = off_diagonal(n)
    present = (reference > 0) & eligible
    absent = (reference == 0) & eligible
    edge_pairs = np.argwhere(present)
    count = max(1, int(round(rate * len(edge_pairs))))
    removed = edge_pairs[rng.choice(len(edge_pairs), count, replace=False)]
    missing = np.zeros((n, n), bool)
    spurious = np.zeros((n, n), bool)
    changed = reference.copy()
    if strategy == "reverse":
        # A difficult mixed condition: reverse real, unreciprocated edges.
        candidates = np.argwhere(present & absent.T)
        if mode != "mixed" or count > len(candidates):
            raise ValueError("reverse corruption requires mixed mode and enough unreciprocated edges")
        removed = candidates[rng.choice(len(candidates), count, replace=False)]
        added = removed[:, ::-1]
    elif strategy == "distance_matched":
        boundaries = np.unique(np.quantile(distances[eligible], np.linspace(0, 1, 21)))
        bins = np.digitize(distances, boundaries[1:-1])
        available = absent.copy()
        added_list = []
        for i, j in removed:
            pool = np.argwhere(available & (bins == bins[i, j]))
            if not len(pool):
                raise ValueError("Empty matching bin; widen distance bins explicitly, not silently")
            pair = pool[rng.integers(len(pool))]
            added_list.append(pair)
            available[tuple(pair)] = False
        added = np.asarray(added_list)
    elif strategy == "random":
        candidates = np.argwhere(absent)
        added = candidates[rng.choice(len(candidates), count, replace=False)]
    else:
        raise ValueError(strategy)
    if mode in ("delete", "mixed"):
        missing[removed[:, 0], removed[:, 1]] = True
        changed[missing] = 0
    if mode in ("add", "mixed"):
        spurious[added[:, 0], added[:, 1]] = True
        changed[spurious] = rng.choice(reference[present], len(added), replace=True)
    if mode not in ("delete", "add", "mixed"):
        raise ValueError(mode)
    return Corruption(changed, missing, spurious,
                      {"rate": rate, "seed": seed, "strategy": strategy, "mode": mode,
                       "deleted": int(missing.sum()), "added": int(spurious.sum())})


def repair(adjacency: np.ndarray, relationship_scores: np.ndarray, remove_budget: int,
           add_budget: int) -> tuple[np.ndarray, list[dict]]:
    """Allowed inputs ONLY: corrupted graph, scores and validation-selected budgets.

    Candidate pools are defined before any edits. A deleted edge is not silently
    re-added during the same repair. Self-loops never enter either pool.
    """
    n = len(adjacency)
    eligible = off_diagonal(n)
    present = np.argwhere((adjacency > 0) & eligible)
    absent = np.argwhere((adjacency == 0) & eligible)
    tie_rng = np.random.default_rng(271828)
    low = np.lexsort((tie_rng.random(len(present)), relationship_scores[tuple(present.T)]))
    high = np.lexsort((tie_rng.random(len(absent)), -relationship_scores[tuple(absent.T)]))
    fixed = adjacency.copy()
    edits = []
    for i, j in present[low[:remove_budget]]:
        fixed[i, j] = 0
        edits.append({"source": int(i), "target": int(j), "operation": "remove",
                      "score": float(relationship_scores[i, j]), "weight": float(adjacency[i, j])})
    global_weights = adjacency[(adjacency > 0) & eligible]
    fallback = float(np.median(global_weights)) if len(global_weights) else 1.0
    for i, j in absent[high[:add_budget]]:
        incident_mask = np.zeros_like(eligible)
        incident_mask[i, :] = incident_mask[:, i] = True
        incident_mask[j, :] = incident_mask[:, j] = True
        weights = adjacency[incident_mask & eligible & (adjacency > 0)]
        weight = float(np.median(weights)) if len(weights) else fallback
        fixed[i, j] = weight
        edits.append({"source": int(i), "target": int(j), "operation": "add",
                      "score": float(relationship_scores[i, j]), "weight": weight})
    return fixed, edits


def candidate_labels(case: Corruption, task: str) -> tuple[np.ndarray, np.ndarray]:
    eligible = off_diagonal(len(case.adjacency))
    if task == "spurious":
        pool = (case.adjacency > 0) & eligible
        return pool, case.spurious[pool]
    if task == "missing":
        pool = (case.adjacency == 0) & eligible
        return pool, case.missing[pool]
    raise ValueError(task)

