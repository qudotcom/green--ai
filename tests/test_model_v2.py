import tempfile
import unittest
from pathlib import Path

import torch

from model_v2 import PairCNNHead, load_head_v2, save_head_v2


class PairCNNHeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.head = PairCNNHead(16, rank=8, channels=8, dropout=0.0, dilations=(1, 2))
        self.head.eval()
        self.embeddings = torch.randn(11, 16)

    def test_shape_symmetry_and_backward(self):
        self.head.train()
        logits = self.head(self.embeddings)
        self.assertEqual(tuple(logits.shape), (8, 11, 11))
        torch.testing.assert_close(logits, logits.transpose(1, 2), rtol=0.0, atol=0.0)
        logits.square().mean().backward()
        self.assertIsNotNone(self.head.residue_projection[1].weight.grad)

    def test_sequence_flip_equivariance(self):
        with torch.inference_mode():
            expected = self.head(self.embeddings).flip(1, 2)
            observed = self.head(self.embeddings.flip(0))
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head_v2.pt"
            save_head_v2(self.head, {"model_key": "test"}, path)
            loaded, metadata = load_head_v2(path)
            with torch.inference_mode():
                expected = self.head(self.embeddings)
                observed = loaded(self.embeddings)
            torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
            self.assertEqual(metadata["model_key"], "test")
            self.assertEqual(loaded.count_parameters(), self.head.count_parameters())


if __name__ == "__main__":
    unittest.main()
