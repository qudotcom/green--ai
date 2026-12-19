import json
from pathlib import Path

import numpy as np


class SpectralDenoiser:
    def __init__(self, weights, biases, hidden_layers, input_dim, feature_indices=None, inference_dtype="float32"):
        self.weights = [np.asarray(weight, dtype=np.float64) for weight in weights]
        self.biases = [np.asarray(bias, dtype=np.float64) for bias in biases]
        self.inference_dtype = np.dtype(inference_dtype)
        if self.inference_dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("inference_dtype must be float32 or float64")
        self._inference_weights = [weight.astype(self.inference_dtype) for weight in self.weights]
        self._inference_biases = [bias.astype(self.inference_dtype) for bias in self.biases]
        self.hidden_layers = [int(width) for width in hidden_layers]
        self.input_dim = int(input_dim)
        self.feature_indices = None if feature_indices is None else np.asarray(feature_indices, dtype=np.int64)
        if len(self.weights) != len(self.biases) or not self.weights:
            raise ValueError("Invalid model parameters")
        if self.feature_indices is not None and self.weights[0].shape[0] != len(self.feature_indices):
            raise ValueError("Feature indices do not match the first layer")

    @classmethod
    def initialize(cls, input_dim, hidden_layers, output_dim, seed=0):
        rng = np.random.default_rng(seed)
        dimensions = [int(input_dim), *[int(width) for width in hidden_layers], int(output_dim)]
        weights = []
        biases = []
        for fan_in, fan_out in zip(dimensions[:-1], dimensions[1:]):
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            biases.append(np.zeros(fan_out, dtype=np.float64))
        return cls(weights, biases, hidden_layers, input_dim)

    def _select_features(self, features):
        if self.feature_indices is None:
            return features
        return features[:, self.feature_indices]

    def forward_with_cache(self, features):
        activation = self._select_features(features)
        activations = [activation]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
            activations.append(activation)
        logits = activation @ self.weights[-1] + self.biases[-1]
        prediction = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return prediction, activations

    def predict_mask(self, features):
        activation = self._select_features(features).astype(self.inference_dtype, copy=False)
        for weight, bias in zip(self._inference_weights[:-1], self._inference_biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        logits = activation @ self._inference_weights[-1] + self._inference_biases[-1]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def count_parameters(self):
        return int(sum(parameter.size for parameter in [*self.weights, *self.biases]))

    def architecture(self):
        return {
            "type": "spectral_mask_mlp",
            "input_dim": self.input_dim,
            "hidden_layers": self.hidden_layers,
            "output_dim": int(self.weights[-1].shape[1]),
            "selected_features": None if self.feature_indices is None else self.feature_indices.tolist(),
            "activation": "relu",
            "output_activation": "sigmoid",
            "inference_dtype": self.inference_dtype.name,
            "parameter_count": self.count_parameters(),
        }

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"weight_{index}": value for index, value in enumerate(self.weights)}
        arrays.update({f"bias_{index}": value for index, value in enumerate(self.biases)})
        np.savez_compressed(destination, architecture=np.array(json.dumps(self.architecture())), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as artifact:
            metadata = json.loads(str(artifact["architecture"]))
            layer_count = len(metadata["hidden_layers"]) + 1
            weights = [artifact[f"weight_{index}"] for index in range(layer_count)]
            biases = [artifact[f"bias_{index}"] for index in range(layer_count)]
            return cls(
                weights,
                biases,
                metadata["hidden_layers"],
                metadata["input_dim"],
                metadata.get("selected_features"),
                metadata.get("inference_dtype", "float32"),
            )
