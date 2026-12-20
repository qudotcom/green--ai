import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.ao import quantization

from model_v3 import load_v3_encoder


VARIANTS = ["FP32", "INT8-ALL", "INT8-FFN", "INT8-ALL-PC", "FP16-WEIGHTS"]
MODEL_KEY = "esm2_650M"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def variant_path(variant):
    return Path("data/raw/v4_quantized") / f"{variant}.pt"


def apply_fp16_weights_inplace(model):
    dynamic_linear = torch.ao.nn.quantized.dynamic.Linear
    count = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            replacement = dynamic_linear(
                child.in_features,
                child.out_features,
                bias_=child.bias is not None,
                dtype=torch.float16,
            )
            bias = None if child.bias is None else child.bias.detach().clone()
            replacement.set_weight_bias(child.weight.detach().to(torch.float16), bias)
            replacement.train(child.training)
            setattr(parent, name, replacement)
            count += 1
    return count


def apply_quantization(model, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    metadata = {
        "variant": variant,
        "model_key": MODEL_KEY,
        "quantization": "none",
        "weight_qconfig": "float32",
        "activation_qconfig": "float32",
        "target_modules": "none",
    }
    if variant == "FP32":
        return metadata
    if variant == "FP16-WEIGHTS":
        target_module_count = apply_fp16_weights_inplace(model)
        metadata.update({
            "quantization": "dynamic_weight_only_module_by_module",
            "weight_qconfig": "float16",
            "target_modules": "all_torch_nn_Linear",
            "target_module_count": target_module_count,
        })
    else:
        if variant == "INT8-ALL-PC":
            qconfig = quantization.default_per_channel_qconfig
            weight_qconfig = "qint8_per_channel_symmetric"
            targets = {nn.Linear: qconfig}
            target_modules = "all_torch_nn_Linear"
            target_module_count = sum(isinstance(module, nn.Linear) for module in model.modules())
        elif variant == "INT8-ALL":
            qconfig = quantization.default_qconfig
            weight_qconfig = "qint8_per_tensor_symmetric"
            targets = {nn.Linear: qconfig}
            target_modules = "all_torch_nn_Linear"
            target_module_count = sum(isinstance(module, nn.Linear) for module in model.modules())
        else:
            qconfig = quantization.default_qconfig
            weight_qconfig = "qint8_per_tensor_symmetric"
            targets = {
                name: qconfig
                for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and (name.endswith("intermediate.dense") or name.endswith("output.dense"))
            }
            target_modules = "encoder_intermediate_and_output_dense"
            target_module_count = len(targets)
        if not targets:
            raise RuntimeError(f"No modules selected for {variant}")
        quantization.quantize_dynamic(model, targets, inplace=True)
        metadata.update({
            "quantization": "dynamic_weight_only",
            "weight_qconfig": weight_qconfig,
            "activation_qconfig": "dynamic_minmax_quint8",
            "target_modules": target_modules,
            "target_module_count": target_module_count,
        })
    model.eval()
    metadata["quantized_module_count"] = sum(
        "quantized" in module.__class__.__module__
        for module in model.modules()
    )
    return metadata


def load_variant(variant, require_artifact=True):
    tokenizer, model, encoder_metadata = load_v3_encoder(MODEL_KEY)
    quantization_metadata = apply_quantization(model, variant)
    artifact = variant_path(variant)
    if variant != "FP32" and require_artifact:
        if not artifact.exists():
            raise FileNotFoundError(f"Missing quantized artifact: {artifact}")
        state_dict = torch.load(artifact, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    encoder_metadata["quantization"] = quantization_metadata
    encoder_metadata["artifact_path"] = None if variant == "FP32" else str(artifact)
    encoder_metadata["artifact_sha256"] = None if variant == "FP32" or not artifact.exists() else file_sha256(artifact)
    return tokenizer, model, encoder_metadata


def tensor_state_metrics(value, metrics):
    if torch.is_tensor(value):
        elements = value.numel()
        if value.is_quantized:
            metrics["quantized_elements"] += elements
            metrics["quantized_bytes"] += elements * value.element_size()
        elif value.dtype == torch.float16:
            metrics["float16_elements"] += elements
            metrics["float16_bytes"] += elements * value.element_size()
        else:
            metrics["float_elements"] += elements
            metrics["float_bytes"] += elements * value.element_size()
    elif isinstance(value, (tuple, list)):
        for item in value:
            tensor_state_metrics(item, metrics)
    elif isinstance(value, dict):
        for item in value.values():
            tensor_state_metrics(item, metrics)


def state_metrics(model):
    metrics = {
        "quantized_elements": 0,
        "quantized_bytes": 0,
        "float16_elements": 0,
        "float16_bytes": 0,
        "float_elements": 0,
        "float_bytes": 0,
    }
    tensor_state_metrics(model.state_dict(), metrics)
    metrics["total_bytes"] = metrics["quantized_bytes"] + metrics["float16_bytes"] + metrics["float_bytes"]
    return metrics
