"""Fit task-specific edge rankers on synthetic corruptions of a reference graph."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .graphs import candidate_labels, off_diagonal


def iterative_repair(adjacency, scorer, remove_budget, add_budget, batch_size=20):
    """Repair a graph in small batches and refresh structural scores each round.

    Previously edited pairs are locked, preventing an edit from being silently
    reversed in a later round.  The routine uses only the corrupted graph, the
    fitted scorer, and validation-selected budgets.
    """
    if min(remove_budget, add_budget, batch_size) < 0 or batch_size == 0:
        raise ValueError("Budgets must be nonnegative and batch_size positive")
    graph = np.asarray(adjacency).copy()
    eligible = off_diagonal(len(graph))
    locked = np.zeros(graph.shape, dtype=bool)
    edits = []
    removed = added = 0
    tie_rng = np.random.default_rng(314159)
    while removed < remove_budget or added < add_budget:
        scores = scorer(graph)
        remove_pairs = np.argwhere((graph > 0) & eligible & ~locked)
        add_pairs = np.argwhere((graph == 0) & eligible & ~locked)
        take_remove = min(batch_size, remove_budget - removed, len(remove_pairs))
        take_add = min(batch_size, add_budget - added, len(add_pairs))
        if take_remove:
            order = np.lexsort((tie_rng.random(len(remove_pairs)),
                                scores[tuple(remove_pairs.T)]))
            chosen = remove_pairs[order[:take_remove]]
            for i, j in chosen:
                edits.append({"source": int(i), "target": int(j),
                              "operation": "remove", "score": float(scores[i, j]),
                              "weight": float(graph[i, j])})
                graph[i, j] = 0
                locked[i, j] = True
            removed += take_remove
        if take_add:
            order = np.lexsort((tie_rng.random(len(add_pairs)),
                                -scores[tuple(add_pairs.T)]))
            chosen = add_pairs[order[:take_add]]
            existing = graph[(graph > 0) & eligible]
            fallback = float(np.median(existing)) if len(existing) else 1.0
            for i, j in chosen:
                incident = np.zeros_like(eligible)
                incident[i, :] = incident[:, i] = True
                incident[j, :] = incident[:, j] = True
                weights = graph[incident & eligible & (graph > 0)]
                weight = float(np.median(weights)) if len(weights) else fallback
                graph[i, j] = weight
                locked[i, j] = True
                edits.append({"source": int(i), "target": int(j),
                              "operation": "add", "score": float(scores[i, j]),
                              "weight": weight})
            added += take_add
        if not take_remove and not take_add:
            break
    return graph, edits


def signal_features(scores):
    return np.stack([
        scores["geographic"], scores["pearson"], scores["window_pearson"],
        scores["lagged_correlation"], scores["lagged_correlation"].T,
    ], axis=-1).astype(np.float32)


def cpiri_signal_features(scores):
    """Add both CPiRi orientations and the temporal-instability component.

    Direction is deliberately not hard-coded: the downstream ranker may use
    sender-to-receiver, receiver-to-sender, or their contrast.  The stability
    gap isolates the quantity removed by the validation-selected penalty.
    """
    base = signal_features(scores)
    mean = scores["cpiri_mean"].astype(np.float32)
    stable = scores["cpiri_stability"].astype(np.float32)
    gap = mean - stable
    cpiri = np.stack([
        mean, mean.T, stable, stable.T, gap, gap.T,
        mean - mean.T, stable - stable.T,
    ], axis=-1)
    return np.concatenate((base, cpiri), axis=-1)


def structural_features(adjacency):
    """Use binary local topology from the corrupted graph, without node IDs."""
    a = ((adjacency > 0) & off_diagonal(len(adjacency))).astype(np.float32)
    out_degree = a.sum(axis=1)
    in_degree = a.sum(axis=0)
    two_hop = a @ a
    three_hop = two_hop @ a
    # A three-step walk can revisit an endpoint and reuse the candidate edge.
    # Remove such walks so this feature measures alternative paths.
    three_hop -= a * (two_hop.diagonal()[:, None] + two_hop.diagonal()[None, :] - a.T)
    return np.stack([
        a.T,
        out_degree[:, None] - a,
        in_degree[None, :] - a,
        np.broadcast_to(in_degree[:, None], a.shape),
        np.broadcast_to(out_degree[None, :], a.shape),
        a @ a.T,
        a.T @ a,
        two_hop,
        two_hop.T,
        three_hop,
    ], axis=-1)


def structural_features_v2(adjacency):
    """Richer directed, weighted topology features for graph denoising.

    Every direct candidate contribution is removed where applicable so the
    classifier cannot identify an edge merely from the edge being scored.
    """
    eligible = off_diagonal(len(adjacency))
    a = ((adjacency > 0) & eligible).astype(np.float32)
    w = np.where(eligible, adjacency, 0).astype(np.float32)
    out_degree = a.sum(axis=1)
    in_degree = a.sum(axis=0)
    out_strength = w.sum(axis=1)
    in_strength = w.sum(axis=0)
    common_out = a @ a.T
    common_in = a.T @ a
    union_out = out_degree[:, None] + out_degree[None, :] - common_out
    union_in = in_degree[:, None] + in_degree[None, :] - common_in
    jaccard_out = np.divide(common_out, union_out, out=np.zeros_like(common_out),
                            where=union_out > 0)
    jaccard_in = np.divide(common_in, union_in, out=np.zeros_like(common_in),
                           where=union_in > 0)
    two_hop = a @ a
    weighted_two_hop = w @ w
    weighted_common_out = w @ w.T
    weighted_common_in = w.T @ w
    degree_product = np.log1p(out_degree[:, None] * in_degree[None, :])
    strength_product = np.log1p(out_strength[:, None] * in_strength[None, :])
    base = structural_features(adjacency)
    extra = np.stack([
        w.T,
        out_strength[:, None] - w,
        in_strength[None, :] - w,
        np.broadcast_to(in_strength[:, None], w.shape),
        np.broadcast_to(out_strength[None, :], w.shape),
        jaccard_out,
        jaccard_in,
        weighted_common_out,
        weighted_common_in,
        weighted_two_hop,
        weighted_two_hop.T,
        degree_product,
        strength_product,
        np.divide(two_hop, np.sqrt((out_degree[:, None] + 1) *
                                   (in_degree[None, :] + 1))),
    ], axis=-1)
    return np.concatenate((base, extra), axis=-1).astype(np.float32)


@dataclass
class EdgeRanker:
    static: np.ndarray
    models: dict
    use_structure: bool

    def __call__(self, adjacency):
        features = self.static
        if self.use_structure:
            features = np.concatenate((features, structural_features(adjacency)), axis=-1)
        eligible = off_diagonal(len(adjacency))
        present = (adjacency > 0) & eligible
        absent = (adjacency == 0) & eligible
        score = np.zeros(adjacency.shape, dtype=np.float64)
        score[absent] = self.models["missing"].predict_proba(features[absent])[:, 1]
        score[present] = -self.models["spurious"].predict_proba(features[present])[:, 1]
        return score


@dataclass
class EdgeRankerV2:
    static: np.ndarray
    models: dict

    def __call__(self, adjacency):
        features = np.concatenate((self.static, structural_features_v2(adjacency)), axis=-1)
        eligible = off_diagonal(len(adjacency))
        present = (adjacency > 0) & eligible
        absent = (adjacency == 0) & eligible
        score = np.zeros(adjacency.shape, dtype=np.float64)
        score[absent] = self.models["missing"].predict_proba(features[absent])[:, 1]
        score[present] = -self.models["spurious"].predict_proba(features[present])[:, 1]
        return score


@dataclass
class EdgeRankerEnsemble:
    """Uncertainty-aware ensemble over synthetic-corruption edge rankers."""
    static: np.ndarray
    models: dict
    uncertainty_penalty: float = 0.0

    def __call__(self, adjacency):
        features = np.concatenate((self.static, structural_features_v2(adjacency)), axis=-1)
        eligible = off_diagonal(len(adjacency))
        present = (adjacency > 0) & eligible
        absent = (adjacency == 0) & eligible
        score = np.zeros(adjacency.shape, dtype=np.float64)
        for task, mask, sign in (("missing", absent, 1.0),
                                 ("spurious", present, -1.0)):
            predictions = np.stack([
                model.predict_proba(features[mask])[:, 1]
                for model in self.models[task]
            ])
            posterior = predictions.mean(axis=0) - self.uncertainty_penalty * predictions.std(axis=0)
            score[mask] = sign * posterior
        return score


def fit_rankers(scores, fitting_cases):
    static = signal_features(scores)
    rng = np.random.default_rng(7403)
    features = {"missing": [], "spurious": []}
    targets = {"missing": [], "spurious": []}
    for case in fitting_cases:
        matrix = np.concatenate((static, structural_features(case.adjacency)), axis=-1)
        for task in features:
            mask, labels = candidate_labels(case, task)
            positives = np.flatnonzero(labels)
            negatives = np.flatnonzero(~labels)
            if not len(positives) or not len(negatives):
                continue
            negative_count = min(len(negatives), 15 * len(positives))
            chosen = np.concatenate((positives, rng.choice(negatives, negative_count, replace=False)))
            features[task].append(matrix[mask][chosen])
            targets[task].append(labels[chosen])
    matrices = {task: np.concatenate(values) for task, values in features.items()}
    labels = {task: np.concatenate(values) for task, values in targets.items()}
    methods = {}
    settings = {}
    for name, use_structure in (("learned_pair_ranker", False), ("structural_ranker", True)):
        width = matrices["missing"].shape[1] if use_structure else static.shape[-1]
        models = {}
        for task, matrix in matrices.items():
            model = HistGradientBoostingClassifier(
                max_iter=120, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=0.08,
                l2_regularization=1.0, early_stopping=False, random_state=7403,
            )
            models[task] = model.fit(matrix[:, :width], labels[task])
        methods[name] = EdgeRanker(static, models, use_structure)
        settings[name] = {
            "trained_on_synthetic_corruptions": True,
            "use_corrupted_graph_structure": use_structure,
            "feature_count": width,
            "fit_examples": {task: len(value) for task, value in labels.items()},
            "model_parameters": models["missing"].get_params(),
        }
    return methods, settings


def fit_cpiri_structural_ranker(scores, fitting_cases):
    """Fit the structural ranker with explicit CPiRi relation features."""
    static = cpiri_signal_features(scores)
    rng = np.random.default_rng(7403)
    features = {"missing": [], "spurious": []}
    targets = {"missing": [], "spurious": []}
    for case in fitting_cases:
        matrix = np.concatenate((static, structural_features(case.adjacency)), axis=-1)
        for task in features:
            mask, labels = candidate_labels(case, task)
            positives = np.flatnonzero(labels)
            negatives = np.flatnonzero(~labels)
            if not len(positives) or not len(negatives):
                continue
            negative_count = min(len(negatives), 15 * len(positives))
            chosen = np.concatenate((
                positives, rng.choice(negatives, negative_count, replace=False)
            ))
            features[task].append(matrix[mask][chosen])
            targets[task].append(labels[chosen])
    matrices = {task: np.concatenate(values) for task, values in features.items()}
    labels = {task: np.concatenate(values) for task, values in targets.items()}
    models = {}
    for task, matrix in matrices.items():
        model = HistGradientBoostingClassifier(
            max_iter=160, max_leaf_nodes=15, min_samples_leaf=40,
            learning_rate=0.06, l2_regularization=1.0,
            early_stopping=False, random_state=7411,
        )
        models[task] = model.fit(matrix, labels[task])
    ranker = EdgeRanker(static, models, use_structure=True)
    settings = {
        "trained_on_synthetic_corruptions": True,
        "use_corrupted_graph_structure": True,
        "explicit_cpiri_features": True,
        "feature_count": int(matrices["missing"].shape[1]),
        "fit_examples": {task: len(value) for task, value in labels.items()},
        "model_parameters": models["missing"].get_params(),
    }
    return ranker, settings


def fit_cpiri_structural_ranker_v2(scores, fitting_cases):
    """Fit the CPiRi ranker with richer directed and weighted topology."""
    static = cpiri_signal_features(scores)
    rng = np.random.default_rng(7421)
    features = {"missing": [], "spurious": []}
    targets = {"missing": [], "spurious": []}
    for case in fitting_cases:
        matrix = np.concatenate((static, structural_features_v2(case.adjacency)), axis=-1)
        for task in features:
            mask, labels = candidate_labels(case, task)
            positives = np.flatnonzero(labels)
            negatives = np.flatnonzero(~labels)
            if not len(positives) or not len(negatives):
                continue
            negative_count = min(len(negatives), 15 * len(positives))
            chosen = np.concatenate((
                positives, rng.choice(negatives, negative_count, replace=False)
            ))
            features[task].append(matrix[mask][chosen])
            targets[task].append(labels[chosen])
    matrices = {task: np.concatenate(values) for task, values in features.items()}
    labels = {task: np.concatenate(values) for task, values in targets.items()}
    models = {}
    for task, matrix in matrices.items():
        model = HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=31, min_samples_leaf=35,
            learning_rate=0.05, l2_regularization=1.5,
            early_stopping=False, random_state=7421,
        )
        models[task] = model.fit(matrix, labels[task])
    ranker = EdgeRankerV2(static, models)
    settings = {
        "trained_on_synthetic_corruptions": True,
        "use_richer_weighted_structure": True,
        "explicit_cpiri_features": True,
        "feature_count": int(matrices["missing"].shape[1]),
        "fit_examples": {task: len(value) for task, value in labels.items()},
        "model_parameters": models["missing"].get_params(),
    }
    return ranker, settings


def fit_cpiri_structural_ranker_ensemble(scores, fitting_cases, ensemble_size=5):
    """Fit a bootstrap-style ensemble and expose disagreement as uncertainty."""
    if ensemble_size < 2:
        raise ValueError("ensemble_size must be at least two")
    static = cpiri_signal_features(scores)
    models = {"missing": [], "spurious": []}
    example_counts = {}
    for member in range(ensemble_size):
        rng = np.random.default_rng(7501 + member)
        features = {"missing": [], "spurious": []}
        targets = {"missing": [], "spurious": []}
        for case in fitting_cases:
            matrix = np.concatenate((static, structural_features_v2(case.adjacency)), axis=-1)
            for task in features:
                mask, labels = candidate_labels(case, task)
                positives = np.flatnonzero(labels)
                negatives = np.flatnonzero(~labels)
                if not len(positives) or not len(negatives):
                    continue
                negative_count = min(len(negatives), 15 * len(positives))
                chosen = np.concatenate((
                    positives, rng.choice(negatives, negative_count, replace=False)
                ))
                features[task].append(matrix[mask][chosen])
                targets[task].append(labels[chosen])
        for task in features:
            matrix = np.concatenate(features[task])
            labels = np.concatenate(targets[task])
            model = HistGradientBoostingClassifier(
                max_iter=180, max_leaf_nodes=31, min_samples_leaf=35,
                learning_rate=0.05, l2_regularization=1.5,
                early_stopping=False, random_state=7501 + member,
            )
            models[task].append(model.fit(matrix, labels))
            example_counts[task] = len(labels)
    ranker = EdgeRankerEnsemble(static, models)
    settings = {
        "trained_on_synthetic_corruptions": True,
        "use_richer_weighted_structure": True,
        "explicit_cpiri_features": True,
        "uncertainty_aware_ensemble": True,
        "ensemble_size": ensemble_size,
        "feature_count": int(static.shape[-1] + structural_features_v2(
            fitting_cases[0].adjacency).shape[-1]),
        "fit_examples_per_member": example_counts,
        "model_parameters": models["missing"][0].get_params(),
    }
    return ranker, settings
