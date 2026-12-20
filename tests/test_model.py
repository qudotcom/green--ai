import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data import pair_indices
from model import DistogramHead, load_head, save_head


class DistogramHeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.head = DistogramHead(16, rank=4, hidden_dim=8, dropout=0.0)
        self.embeddings = torch.randn(12, 16)
        self.first_numpy, self.second_numpy = pair_indices(12, 3)
        self.first = torch.from_numpy(self.first_numpy)
        self.second = torch.from_numpy(self.second_numpy)

    def test_forward_shape_and_backward(self):
        logits = self.head(self.embeddings, self.first, self.second)
        self.assertEqual(tuple(logits.shape), (len(self.first_numpy), 8))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        self.assertIsNotNone(self.head.residue_projection[1].weight.grad)

    def test_save_load_preserves_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.pt"
            save_head(self.head, {"model_key": "test"}, path)
            loaded, metadata = load_head(path)
            with torch.inference_mode():
                expected = self.head(self.embeddings, self.first, self.second)
                observed = loaded(self.embeddings, self.first, self.second)
            torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
            self.assertEqual(metadata["model_key"], "test")
            self.assertEqual(loaded.count_parameters(), self.head.count_parameters())

    def test_position_features_capture_long_range(self):
        short = self.head.position_features(torch.tensor([0]), torch.tensor([6]))
        long = self.head.position_features(torch.tensor([0]), torch.tensor([96]))
        self.assertEqual(tuple(short.shape), (1, 7))
        self.assertFalse(torch.allclose(short, long))


if __name__ == "__main__":
    unittest.main()
