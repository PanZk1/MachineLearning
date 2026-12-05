"""Small graph tests that do not require the raw dataset or model training."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_repair.graphs import candidate_labels, corrupt
from graph_repair.metrics import forecast_metrics, gap_recovered, ranking_metrics
from graph_repair.structural_repair import cpiri_signal_features, iterative_repair, structural_features_v2


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.a = np.eye(6, dtype=np.float32)
        self.a[np.arange(5), np.arange(1, 6)] = np.linspace(.3, .7, 5)
        self.distance = np.abs(np.arange(6)[:, None] - np.arange(6)).astype(float)

    def test_corruption_and_candidate_labels(self):
        case = corrupt(self.a, self.distance, .2, 41)
        self.assertEqual(case.missing.sum(), 1)
        self.assertEqual(case.spurious.sum(), 1)
        for task in ("missing", "spurious"):
            pool, labels = candidate_labels(case, task)
            self.assertFalse(pool.diagonal().any())
            self.assertEqual(labels.sum(), 1)
        np.testing.assert_array_equal(case.adjacency.diagonal(), self.a.diagonal())

    def test_iterative_repair_locks_pairs_and_preserves_self_loops(self):
        case = corrupt(self.a, self.distance, .2, 41)
        def scorer(_):
            scores = np.full_like(self.a, .5)
            scores[case.spurious] = -1
            scores[case.missing] = 2
            return scores
        repaired, edits = iterative_repair(case.adjacency, scorer, 1, 1, 1)
        np.testing.assert_array_equal(repaired > 0, self.a > 0)
        np.testing.assert_array_equal(repaired.diagonal(), self.a.diagonal())
        self.assertEqual(len(edits), 2)
        self.assertEqual(len({(e['source'], e['target']) for e in edits}), 2)

    def test_feature_dimensions_and_directions(self):
        scores = {name: np.zeros((3, 3), dtype=np.float32) for name in
                  ("geographic", "pearson", "window_pearson", "lagged_correlation")}
        scores["cpiri_mean"] = np.arange(9, dtype=np.float32).reshape(3, 3)
        scores["cpiri_stability"] = scores["cpiri_mean"] - .5
        features = cpiri_signal_features(scores)
        self.assertEqual(features.shape[-1], 13)
        self.assertEqual(features[0, 1, 5], 1)
        self.assertEqual(features[0, 1, 6], 3)
        topology = structural_features_v2(self.a)
        self.assertEqual(topology.shape[-1], 24)
        self.assertTrue(np.isfinite(topology).all())

    def test_masks_ranking_and_recovery(self):
        self.assertEqual(forecast_metrics(np.array([2, 100]), np.array([1, 0]))['mae'], 1)
        self.assertEqual(ranking_metrics([1, 0, 1, 0], [.8, .7, .6, .1], 2)['precision_at_k'], .5)
        self.assertIsNone(gap_recovered(3, 3, 2))
        self.assertEqual(gap_recovered(2, 4, 3), .5)


if __name__ == "__main__":
    unittest.main()
