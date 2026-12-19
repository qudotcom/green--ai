import tempfile
import unittest
from pathlib import Path

import numpy as np

from model import SpectralDenoiser
from train import mask_loss


class SpectralDenoiserTest(unittest.TestCase):
    def setUp(self):
        self.model = SpectralDenoiser.initialize(8, [4], 8, seed=7)
        self.features = np.random.default_rng(11).normal(size=(6, 8))

    def test_inference_is_float32_and_training_forward_is_float64(self):
        prediction = self.model.predict_mask(self.features)
        _, activations = self.model.forward_with_cache(self.features)
        self.assertEqual(prediction.dtype, np.dtype("float32"))
        self.assertEqual(activations[0].dtype, np.dtype("float64"))
        self.assertEqual(self.model.weights[0].dtype, np.dtype("float64"))

    def test_validation_loss_uses_current_weights(self):
        targets = np.random.default_rng(13).uniform(size=(6, 8))
        initial_loss = mask_loss(self.model, self.features, targets)
        self.model.weights[-1] += 0.05
        expected = float(np.mean((self.model.forward_with_cache(self.features)[0] - targets) ** 2))
        self.assertAlmostEqual(mask_loss(self.model, self.features, targets), expected, places=12)
        self.assertNotEqual(initial_loss, expected)

    def test_save_load_preserves_architecture_and_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            self.model.save(path)
            loaded = SpectralDenoiser.load(path)
            np.testing.assert_allclose(
                self.model.predict_mask(self.features),
                loaded.predict_mask(self.features),
                rtol=0.0,
                atol=0.0,
            )
            self.assertEqual(loaded.architecture()["inference_dtype"], "float32")
            self.assertEqual(loaded.count_parameters(), self.model.count_parameters())


if __name__ == "__main__":
    unittest.main()
