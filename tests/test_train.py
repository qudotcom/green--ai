import unittest

import numpy as np
import torch

from train import distillation_loss, sample_pair_indices


class TrainTest(unittest.TestCase):
    def test_balanced_pair_sampling(self):
        labels = np.tile(np.arange(8), 20)
        selected = sample_pair_indices(labels, np.random.default_rng(4), 32)
        self.assertEqual(len(selected), 32)
        self.assertEqual(len(np.unique(selected)), 32)
        self.assertEqual(set(np.bincount(labels[selected], minlength=8)), {4})

    def test_distillation_loss_and_gradient(self):
        student = torch.randn(16, 8, requires_grad=True)
        teacher = torch.randn(16, 8)
        identical = distillation_loss(student, student, 2.0)
        self.assertAlmostEqual(float(identical.detach()), 0.0, places=6)
        loss = distillation_loss(student, teacher, 2.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(student.grad)


if __name__ == "__main__":
    unittest.main()
