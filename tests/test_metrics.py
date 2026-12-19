import unittest

import numpy as np

from eval import binary_ranking_metrics, confusion_metrics, contact_probabilities, top_l_metrics


class MetricsTest(unittest.TestCase):
    def test_contact_probability_for_uniform_logits(self):
        probabilities = contact_probabilities(np.zeros((4, 8), dtype=np.float32))
        np.testing.assert_allclose(probabilities, np.full(4, 0.375), rtol=1e-6)

    def test_ranking_metrics_perfect_and_tied(self):
        perfect = binary_ranking_metrics(np.asarray([0.1, 0.2, 0.8, 0.9]), np.asarray([0, 0, 1, 1]))
        self.assertAlmostEqual(perfect["roc_auc"], 1.0)
        self.assertAlmostEqual(perfect["average_precision"], 1.0)
        tied = binary_ranking_metrics(np.asarray([0.5, 0.5]), np.asarray([0, 1]))
        self.assertAlmostEqual(tied["roc_auc"], 0.5)
        self.assertAlmostEqual(tied["average_precision"], 0.5)

    def test_top_l_long_range(self):
        first = np.asarray([0, 0, 0])
        second = np.asarray([6, 24, 30])
        scores = np.asarray([0.1, 0.9, 0.8])
        labels = np.asarray([0, 1, 1])
        metrics = top_l_metrics(scores, labels, first, second, 32)
        self.assertAlmostEqual(metrics["top_l_long"], 1.0)
        self.assertAlmostEqual(metrics["top_l_5_long"], 1.0)
        self.assertAlmostEqual(metrics["top_l_medium"], 2.0 / 3.0)

    def test_confusion_metrics_perfect(self):
        confusion = np.diag([2, 3, 4, 1, 2, 1, 3, 2])
        metrics = confusion_metrics(confusion)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["weighted_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
