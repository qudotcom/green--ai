import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from contact_head import attention_features, attention_pair_features
from data.audit_casp16_identity import alignment_identity
from data.contact_dataset import contact_matrix, sample_long_range_pairs, select_benchmark_records
from eval_v3 import METRIC_KEYS, long_range_metrics, target_macro_metrics
from model_v3 import predict_pair_scores
from train_v3 import mixed_distillation_loss


class ContactDatasetV3Test(unittest.TestCase):
    def test_long_range_sampling_is_deterministic_and_balanced(self):
        record = {
            "index": 7,
            "id": "synthetic",
            "length": 80,
            "sequence": "A" * 80,
            "contacts": {(index, index + 24) for index in range(56)} | {(0, 79)},
        }
        first_sample = sample_long_range_pairs(record, seed=49)
        second_sample = sample_long_range_pairs(record, seed=49)
        for key in ("first", "second", "labels"):
            np.testing.assert_array_equal(first_sample[key], second_sample[key])
        self.assertLessEqual(len(first_sample["labels"]), 128)
        self.assertLessEqual(int(first_sample["labels"].sum()), 64)
        self.assertLessEqual(int((1 - first_sample["labels"]).sum()), 64)
        self.assertTrue(np.all(first_sample["second"] - first_sample["first"] >= 24))
        expected = contact_matrix(record)[first_sample["first"], first_sample["second"]]
        np.testing.assert_array_equal(first_sample["labels"], expected)

    def test_benchmark_selection_uses_sorted_lengths_and_linspace(self):
        records = [
            {"id": "c", "length": 30},
            {"id": "a", "length": 10},
            {"id": "b", "length": 20},
            {"id": "d", "length": 40},
        ]
        selected = select_benchmark_records(records, 3)
        self.assertEqual([record["id"] for record in selected], ["a", "b", "d"])


class MetricsV3Test(unittest.TestCase):
    def test_perfect_long_range_ranking(self):
        metrics = long_range_metrics(
            np.asarray([0.1, 0.9, 0.8, 0.7]),
            np.asarray([0, 1, 1, 0]),
            10,
        )
        self.assertEqual(metrics["top_l_long"], 0.5)
        self.assertEqual(metrics["top_l_5_long"], 1.0)
        self.assertEqual(metrics["roc_auc_long"], 1.0)
        self.assertEqual(metrics["average_precision_long"], 1.0)

    def test_casp_target_macro_does_not_overweight_duplicate_rows(self):
        per_protein = []
        for target, value in (("A", 0.0), ("A", 1.0), ("B", 0.0)):
            per_protein.append({
                "target": target,
                "metrics": {key: value for key in METRIC_KEYS},
            })
        summary, targets = target_macro_metrics(per_protein)
        self.assertEqual(len(targets), 2)
        self.assertAlmostEqual(summary["top_l_5_long"], 0.25)
        self.assertEqual(summary["row_count"], 3)


class ModelV3Test(unittest.TestCase):
    def test_pairwise_apc_matches_materialized_matrix(self):
        generator = torch.Generator().manual_seed(11)
        attentions = torch.rand((1, 3, 34, 34), generator=generator)
        first = np.asarray([0, 1, 4, 20])
        second = np.asarray([24, 25, 28, 31])
        expected = attention_features(attentions, 32, first, second)
        observed = attention_pair_features(attentions, 32, first, second).numpy()
        np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-7)

    def test_pair_prediction_matches_direct_standardized_regression(self):
        features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        official = (torch.tensor([0.2, -0.1]), torch.tensor(0.3))
        candidate = {
            "weight": np.asarray([0.4, -0.2], dtype=np.float32),
            "bias": np.asarray(0.1, dtype=np.float32),
            "mean": np.asarray([0.5, 1.0], dtype=np.float32),
            "scale": np.asarray([2.0, 4.0], dtype=np.float32),
        }
        with patch("model_v3.iter_pair_features", return_value=iter([(0, features)])):
            scores = predict_pair_scores(
                None,
                None,
                "AA",
                np.asarray([0, 0, 0]),
                np.asarray([24, 25, 26]),
                official=official,
                candidates={"candidate": candidate},
            )
        expected_official = torch.sigmoid(features @ official[0] + official[1]).numpy()
        standardized = (features.numpy() - candidate["mean"]) / candidate["scale"]
        expected_candidate = 1.0 / (1.0 + np.exp(-(standardized @ candidate["weight"] + candidate["bias"])))
        np.testing.assert_allclose(scores["official"], expected_official, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(scores["candidate"], expected_candidate, rtol=1e-6, atol=1e-7)

    def test_mixed_distillation_loss_masks_unsupervised_teacher_rows(self):
        logits = torch.tensor([0.2, -0.4, 0.7], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 1.0])
        teacher = torch.tensor([0.8, float("nan"), 0.3])
        losses = mixed_distillation_loss(logits, labels, teacher, 2.0)
        hard = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        soft_targets = torch.sigmoid(torch.logit(teacher[[0, 2]]) / 2.0)
        soft = F.binary_cross_entropy_with_logits(logits[[0, 2]] / 2.0, soft_targets, reduction="none")
        torch.testing.assert_close(losses[1], hard[1])
        torch.testing.assert_close(losses[[0, 2]], 0.5 * hard[[0, 2]] + 0.5 * soft)
        losses.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


class IdentityAuditV3Test(unittest.TestCase):
    def test_global_identity(self):
        self.assertEqual(alignment_identity("ACDE", "ACDE")["identity"], 1.0)
        self.assertEqual(alignment_identity("ACDE", "ACDT")["identity"], 0.75)


if __name__ == "__main__":
    unittest.main()
