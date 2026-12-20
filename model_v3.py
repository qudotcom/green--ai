from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, EsmModel
from transformers.utils import try_to_load_from_cache

from contact_head import attention_pair_features, iter_attention_layers, load_contact_regression
from esm_utils import MODELS


class AttentionLogisticRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, features):
        return self.linear(features).squeeze(-1)


def load_v3_encoder(model_key):
    if model_key not in MODELS:
        raise ValueError(f"Unknown model key: {model_key}")
    checkpoint = MODELS[model_key]["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = EsmModel.from_pretrained(
        checkpoint,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    model.requires_grad_(False)
    parameter_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if not name.startswith("pooler.")
    )
    cached_config = try_to_load_from_cache(checkpoint, "config.json")
    revision = Path(cached_config).parent.name if cached_config else getattr(model.config, "_commit_hash", None)
    metadata = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "revision": revision,
        "dimension": int(model.config.hidden_size),
        "parameter_count": int(parameter_count),
        "attention_implementation": "eager",
        "layers": int(model.config.num_hidden_layers),
        "heads_per_layer": int(model.config.num_attention_heads),
    }
    if metadata["dimension"] != MODELS[model_key]["dimension"]:
        raise ValueError(f"Unexpected hidden dimension for {model_key}")
    return tokenizer, model, metadata


def load_official_head(model_key):
    return load_contact_regression(f"artifacts/contact_regression/{model_key}.pt")


def iter_pair_features(tokenizer, model, sequence, first, second):
    first_tensor = torch.as_tensor(first, dtype=torch.long)
    second_tensor = torch.as_tensor(second, dtype=torch.long)
    for layer_index, attentions in iter_attention_layers(tokenizer, model, sequence):
        features = attention_pair_features(attentions, len(sequence), first_tensor, second_tensor)
        yield layer_index, features


def extract_sample_features(tokenizer, model, sequence, first, second):
    blocks = []
    expected_channels = None
    for layer_index, features in iter_pair_features(tokenizer, model, sequence, first, second):
        if expected_channels is None:
            expected_channels = features.shape[1]
        elif features.shape[1] != expected_channels:
            raise ValueError("Attention head count changed between layers")
        blocks.append(features.cpu().numpy().astype(np.float32))
    if not blocks:
        raise ValueError("The encoder has no attention layers")
    return np.concatenate(blocks, axis=1)


def official_sample_probabilities(tokenizer, model, sequence, first, second, weight, bias):
    logits = torch.zeros(len(first), dtype=torch.float32)
    channels = 0
    for layer_index, features in iter_pair_features(tokenizer, model, sequence, first, second):
        heads = features.shape[1]
        layer_weight = weight[layer_index * heads:(layer_index + 1) * heads]
        logits += features @ layer_weight
        channels += heads
    if channels != weight.numel():
        raise ValueError(f"Official head has {weight.numel()} channels but encoder produced {channels}")
    return torch.sigmoid(logits + bias).cpu().numpy().astype(np.float32)


def load_logistic_checkpoint(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    return {
        "weight": state["linear.weight"].detach().float().cpu().numpy().reshape(-1),
        "bias": state["linear.bias"].detach().float().cpu().numpy().reshape(()),
        "mean": payload["feature_mean"].detach().float().cpu().numpy(),
        "scale": payload["feature_scale"].detach().float().cpu().numpy(),
        "metadata": payload["metadata"],
        "epoch": int(payload["epoch"]),
    }


def predict_pair_scores(tokenizer, model, sequence, first, second, official=None, candidates=None):
    candidates = candidates or {}
    logits = {}
    offsets = {}
    if official is not None:
        weight, bias = official
        logits["official"] = torch.zeros(len(first), dtype=torch.float32)
        offsets["official"] = float(bias)
    for name, candidate in candidates.items():
        weight = candidate["weight"]
        scale = candidate["scale"]
        mean = candidate["mean"]
        coefficient = weight / scale
        logits[name] = torch.zeros(len(first), dtype=torch.float32)
        offsets[name] = float(candidate["bias"] - np.dot(mean, coefficient))
        candidate["coefficient"] = coefficient
    channels = 0
    for layer_index, features in iter_pair_features(tokenizer, model, sequence, first, second):
        heads = features.shape[1]
        start = layer_index * heads
        stop = start + heads
        if official is not None:
            logits["official"] += features @ official[0][start:stop]
        for name, candidate in candidates.items():
            logits[name] += features @ torch.from_numpy(candidate["coefficient"][start:stop])
        channels += heads
    if official is not None and channels != official[0].numel():
        raise ValueError(f"Official head has {official[0].numel()} channels but encoder produced {channels}")
    for name, candidate in candidates.items():
        if channels != candidate["weight"].size:
            raise ValueError(f"Candidate {name} has {candidate['weight'].size} channels but encoder produced {channels}")
    return {
        name: torch.sigmoid(values + offsets[name]).cpu().numpy().astype(np.float32)
        for name, values in logits.items()
    }
