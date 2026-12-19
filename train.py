import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path

import numpy as np

from carbon_utils import CarbonMeasurement, save_json
from eval import N_FREQ, features_from_spectrum, ideal_ratio_mask, load_split, spectrum_from_audio
from model import SpectralDenoiser


def training_arrays(split):
    spectrum = spectrum_from_audio(split["noisy"])
    features = features_from_spectrum(spectrum)
    targets = ideal_ratio_mask(split["clean"], split["noisy"])
    return features, targets


def mask_loss(model, features, targets):
    prediction = model.forward_with_cache(features)[0]
    return float(np.mean((prediction - targets) ** 2))


def train_model(model, train_data, validation_data, epochs, batch_size, learning_rate, weight_decay, seed):
    train_features, train_targets = train_data
    validation_features, validation_targets = validation_data
    rng = np.random.default_rng(seed)
    first_moment_w = [np.zeros_like(weight) for weight in model.weights]
    second_moment_w = [np.zeros_like(weight) for weight in model.weights]
    first_moment_b = [np.zeros_like(bias) for bias in model.biases]
    second_moment_b = [np.zeros_like(bias) for bias in model.biases]
    beta1 = 0.9
    beta2 = 0.999
    adam_epsilon = 1e-8
    step = 0
    best_loss = float("inf")
    best_weights = [weight.copy() for weight in model.weights]
    best_biases = [bias.copy() for bias in model.biases]
    history = []
    sample_count = len(train_features)
    for epoch in range(epochs):
        order = rng.permutation(sample_count)
        batch_losses = []
        for start in range(0, sample_count, batch_size):
            indices = order[start:start + batch_size]
            features = train_features[indices]
            targets = train_targets[indices]
            prediction, activations = model.forward_with_cache(features)
            batch_losses.append(float(np.mean((prediction - targets) ** 2)))
            delta = (2.0 / prediction.size) * (prediction - targets) * prediction * (1.0 - prediction)
            gradient_w = [None] * len(model.weights)
            gradient_b = [None] * len(model.biases)
            for layer in range(len(model.weights) - 1, -1, -1):
                gradient_w[layer] = activations[layer].T @ delta + weight_decay * model.weights[layer]
                gradient_b[layer] = np.sum(delta, axis=0)
                if layer > 0:
                    delta = (delta @ model.weights[layer].T) * (activations[layer] > 0.0)
            gradient_norm = np.sqrt(sum(float(np.sum(gradient**2)) for gradient in gradient_w))
            scale = min(1.0, 5.0 / (gradient_norm + 1e-12))
            step += 1
            for layer in range(len(model.weights)):
                gradient_w[layer] *= scale
                gradient_b[layer] *= scale
                first_moment_w[layer] = beta1 * first_moment_w[layer] + (1.0 - beta1) * gradient_w[layer]
                second_moment_w[layer] = beta2 * second_moment_w[layer] + (1.0 - beta2) * gradient_w[layer] ** 2
                first_moment_b[layer] = beta1 * first_moment_b[layer] + (1.0 - beta1) * gradient_b[layer]
                second_moment_b[layer] = beta2 * second_moment_b[layer] + (1.0 - beta2) * gradient_b[layer] ** 2
                corrected_m_w = first_moment_w[layer] / (1.0 - beta1**step)
                corrected_v_w = second_moment_w[layer] / (1.0 - beta2**step)
                corrected_m_b = first_moment_b[layer] / (1.0 - beta1**step)
                corrected_v_b = second_moment_b[layer] / (1.0 - beta2**step)
                model.weights[layer] -= learning_rate * corrected_m_w / (np.sqrt(corrected_v_w) + adam_epsilon)
                model.biases[layer] -= learning_rate * corrected_m_b / (np.sqrt(corrected_v_b) + adam_epsilon)
        train_loss = float(np.mean(batch_losses))
        validation_loss = mask_loss(model, validation_features, validation_targets)
        history.append({"epoch": epoch + 1, "train_mask_mse": train_loss, "validation_mask_mse": validation_loss})
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_weights = [weight.copy() for weight in model.weights]
            best_biases = [bias.copy() for bias in model.biases]
    model.weights = best_weights
    model.biases = best_biases
    return model, history, best_loss


def parse_hidden_layers(value):
    if not value.strip():
        return []
    return [int(width) for width in value.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--hidden-layers", default="24")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project-name", default="training")
    args = parser.parse_args()
    hidden_layers = parse_hidden_layers(args.hidden_layers)
    config = {
        "hidden_layers": hidden_layers,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }
    carbon = CarbonMeasurement(args.project_name)
    try:
        with carbon:
            train_split = load_split("train")
            validation_split = load_split("validation")
            train_data = training_arrays(train_split)
            validation_data = training_arrays(validation_split)
            model = SpectralDenoiser.initialize(N_FREQ, hidden_layers, N_FREQ, args.seed)
            model, history, best_validation_loss = train_model(
                model,
                train_data,
                validation_data,
                args.epochs,
                args.batch_size,
                args.learning_rate,
                args.weight_decay,
                args.seed,
            )
    except Exception as error:
        save_json(args.metrics, {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "config": config,
            "carbon": carbon.summary(),
        })
        raise
    model.save(args.output)
    result = {
        "status": "success",
        "model_path": str(args.output),
        "config": config,
        "model": model.architecture(),
        "best_validation_mask_mse": float(best_validation_loss),
        "history": history,
        "carbon": carbon.summary(),
    }
    save_json(args.metrics, result)
    print(json.dumps({
        "output": str(Path(args.output)),
        "parameter_count": model.count_parameters(),
        "best_validation_mask_mse": result["best_validation_mask_mse"],
        "training_emissions_g": result["carbon"]["emissions_g"],
        "duration_s": result["carbon"]["duration_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
