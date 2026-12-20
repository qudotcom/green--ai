from pathlib import Path

import numpy as np
import torch


def load_contact_regression(path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = checkpoint["model"] if "model" in checkpoint else checkpoint
    weight = model["contact_head.regression.weight"].detach().float().cpu()
    bias = model["contact_head.regression.bias"].detach().float().cpu()
    if weight.ndim != 2 or weight.shape[0] != 1 or bias.numel() != 1:
        raise ValueError("Unexpected contact regression shapes")
    return weight[0], bias.reshape(())


def attention_logits(attentions, weight, length):
    attentions = attentions[..., 1:length + 1, 1:length + 1].float()
    batch_size, channels, _, _ = attentions.shape
    if weight.numel() != channels:
        raise ValueError(f"Regression has {weight.numel()} channels but attentions have {channels}")
    attentions = attentions + attentions.transpose(-1, -2)
    row_sum = attentions.sum(-1, keepdim=True)
    column_sum = attentions.sum(-2, keepdim=True)
    total_sum = attentions.sum((-1, -2), keepdim=True).clamp_min(1e-12)
    corrected = attentions - row_sum * column_sum / total_sum
    return torch.einsum("bcij,c->bij", corrected, weight.to(corrected.device))


def predict_contacts_full(tokenizer, model, sequence, weight, bias):
    encoded = tokenizer(sequence, return_tensors="pt")
    with torch.inference_mode():
        output = model(**encoded, output_attentions=True)
        attentions = torch.stack(output.attentions, dim=1)
        batch_size, layers, heads, sequence_length, _ = attentions.shape
        attentions = attentions.reshape(batch_size, layers * heads, sequence_length, sequence_length)
        logits = attention_logits(attentions, weight, len(sequence))
        return torch.sigmoid(logits[0] + bias.to(logits.device)).cpu().numpy().astype(np.float32)


def predict_contacts_streaming(tokenizer, model, sequence, weight, bias):
    encoded = tokenizer(sequence, return_tensors="pt")
    input_ids = encoded["input_ids"]
    length = len(sequence)
    with torch.inference_mode():
        hidden = model.embeddings(input_ids=input_ids, attention_mask=encoded.get("attention_mask"), position_ids=None)
        attention_mask, _ = model._create_attention_masks(
            attention_mask=encoded.get("attention_mask"),
            encoder_attention_mask=None,
            embedding_output=hidden,
            encoder_hidden_states=None,
            cache=None,
            position_ids=None,
        )
        if model.position_embedding_type == "rotary":
            position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
            position_embeddings = model.rotary_emb(hidden, position_ids)
        else:
            position_embeddings = None
        logits = torch.zeros((1, length, length), dtype=torch.float32, device=hidden.device)
        for layer_index, layer in enumerate(model.encoder.layer):
            normalized = layer.attention.LayerNorm(hidden)
            attention_output, attentions = layer.attention.self(
                normalized,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                output_attentions=True,
            )
            if attentions is None:
                raise RuntimeError("Streaming contact prediction requires eager attentions")
            heads = attentions.shape[1]
            layer_weight = weight[layer_index * heads:(layer_index + 1) * heads]
            logits += attention_logits(attentions, layer_weight, length).to(logits.device)
            attention_output = layer.attention.output(attention_output, hidden)
            hidden = layer.feed_forward_chunk(attention_output)
        return torch.sigmoid(logits[0] + bias.to(logits.device)).cpu().numpy().astype(np.float32)
