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


def average_product_correct(attentions, length):
    attentions = attentions[..., 1:length + 1, 1:length + 1].float()
    attentions = attentions + attentions.transpose(-1, -2)
    row_sum = attentions.sum(-1, keepdim=True)
    column_sum = attentions.sum(-2, keepdim=True)
    total_sum = attentions.sum((-1, -2), keepdim=True).clamp_min(1e-12)
    return attentions - row_sum * column_sum / total_sum


def attention_logits(attentions, weight, length):
    corrected = average_product_correct(attentions, length)
    channels = corrected.shape[1]
    if weight.numel() != channels:
        raise ValueError(f"Regression has {weight.numel()} channels but attentions have {channels}")
    return torch.einsum("bcij,c->bij", corrected, weight.to(corrected.device))


def attention_features(attentions, length, first, second):
    corrected = average_product_correct(attentions, length)
    first_tensor = torch.as_tensor(first, dtype=torch.long, device=corrected.device)
    second_tensor = torch.as_tensor(second, dtype=torch.long, device=corrected.device)
    return corrected[0][:, first_tensor, second_tensor].transpose(0, 1).cpu().numpy().astype(np.float32)


def attention_pair_features(attentions, length, first, second):
    cropped = attentions[..., 1:length + 1, 1:length + 1].float()
    symmetrized = cropped + cropped.transpose(-1, -2)
    row_sum = symmetrized.sum(-1)
    column_sum = symmetrized.sum(-2)
    total_sum = symmetrized.sum((-1, -2)).clamp_min(1e-12)
    first_tensor = torch.as_tensor(first, dtype=torch.long, device=cropped.device)
    second_tensor = torch.as_tensor(second, dtype=torch.long, device=cropped.device)
    pairs = symmetrized[0][:, first_tensor, second_tensor]
    rows = row_sum[0][:, first_tensor]
    columns = column_sum[0][:, second_tensor]
    totals = total_sum[0]
    corrected = pairs - rows * columns / totals[:, None]
    return corrected.transpose(0, 1).contiguous()


def predict_contacts_full(tokenizer, model, sequence, weight, bias):
    encoded = tokenizer(sequence, return_tensors="pt")
    with torch.inference_mode():
        output = model(**encoded, output_attentions=True)
        attentions = torch.stack(output.attentions, dim=1)
        batch_size, layers, heads, sequence_length, _ = attentions.shape
        attentions = attentions.reshape(batch_size, layers * heads, sequence_length, sequence_length)
        logits = attention_logits(attentions, weight, len(sequence))
        return torch.sigmoid(logits[0] + bias.to(logits.device)).cpu().numpy().astype(np.float32)


def iter_attention_layers(tokenizer, model, sequence):
    encoded = tokenizer(sequence, return_tensors="pt")
    input_ids = encoded["input_ids"]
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
            attention_output = layer.attention.output(attention_output, hidden)
            hidden = layer.feed_forward_chunk(attention_output)
            yield layer_index, attentions


def predict_contacts_streaming(tokenizer, model, sequence, weight, bias):
    length = len(sequence)
    logits = None
    for layer_index, attentions in iter_attention_layers(tokenizer, model, sequence):
        heads = attentions.shape[1]
        layer_weight = weight[layer_index * heads:(layer_index + 1) * heads]
        layer_logits = attention_logits(attentions, layer_weight, length)
        if logits is None:
            logits = torch.zeros_like(layer_logits)
        logits += layer_logits.to(logits.device)
    if logits is None:
        raise ValueError("The encoder has no attention layers")
    return torch.sigmoid(logits[0] + bias.to(logits.device)).cpu().numpy().astype(np.float32)
