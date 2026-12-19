from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import try_to_load_from_cache

MODELS = {
    "esm2_650M": {"checkpoint": "facebook/esm2_t33_650M_UR50D", "dimension": 1280},
    "esm2_150M": {"checkpoint": "facebook/esm2_t30_150M_UR50D", "dimension": 640},
    "esm2_35M": {"checkpoint": "facebook/esm2_t12_35M_UR50D", "dimension": 480},
    "esm2_8M": {"checkpoint": "facebook/esm2_t6_8M_UR50D", "dimension": 320},
}


def load_encoder(model_key):
    if model_key not in MODELS:
        raise ValueError(f"Unknown model key: {model_key}")
    checkpoint = MODELS[model_key]["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint)
    model.eval()
    model.requires_grad_(False)
    parameter_count = sum(parameter.numel() for name, parameter in model.named_parameters() if not name.startswith("pooler."))
    cached_config = try_to_load_from_cache(checkpoint, "config.json")
    revision = Path(cached_config).parent.name if cached_config else getattr(model.config, "_commit_hash", None)
    metadata = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "revision": revision,
        "dimension": int(model.config.hidden_size),
        "parameter_count": int(parameter_count),
    }
    if metadata["dimension"] != MODELS[model_key]["dimension"]:
        raise ValueError(f"Unexpected hidden dimension for {model_key}")
    return tokenizer, model, metadata


def embed_batch(tokenizer, model, sequences):
    encoded = tokenizer(list(sequences), return_tensors="pt", padding=True)
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
    embeddings = []
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        embeddings.append(hidden[index, 1:length + 1].detach().cpu().numpy().astype(np.float32))
    return embeddings


def embedding_path(model_key, record_id, root="embeddings"):
    return Path(root) / model_key / f"{record_id}.npy"


def save_embedding(model_key, record_id, embedding, root="embeddings"):
    destination = embedding_path(model_key, record_id, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, embedding.astype(np.float32), allow_pickle=False)
    return destination


def load_cached_embeddings(model_key, records, root="embeddings"):
    expected_dimension = MODELS[model_key]["dimension"]
    embeddings = []
    for record in records:
        path = embedding_path(model_key, record["id"], root)
        embedding = np.load(path, allow_pickle=False)
        if embedding.shape != (record["length"], expected_dimension):
            raise ValueError(f"Invalid embedding shape for {record['id']}: {embedding.shape}")
        embeddings.append(embedding.astype(np.float32))
    return embeddings
