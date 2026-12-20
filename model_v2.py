import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

POSITION_CENTERS = (6.0, 12.0, 24.0, 48.0, 96.0)
POSITION_WIDTHS = (3.0, 6.0, 12.0, 24.0, 48.0)
POSITION_DIM = 2 + len(POSITION_CENTERS)


def symmetric_depthwise(convolution, inputs):
    weight = 0.5 * (convolution.weight + convolution.weight.flip(2, 3))
    return F.conv2d(
        inputs,
        weight,
        convolution.bias,
        convolution.stride,
        convolution.padding,
        convolution.dilation,
        convolution.groups,
    )


class DepthwiseResidualBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        if channels % 4 != 0:
            raise ValueError("Channels must be divisible by 4")
        self.norm1 = nn.GroupNorm(4, channels)
        self.depthwise1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False)
        self.pointwise1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm2 = nn.GroupNorm(4, channels)
        self.depthwise2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False)
        self.pointwise2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, inputs):
        residual = inputs
        outputs = self.norm1(inputs)
        outputs = symmetric_depthwise(self.depthwise1, outputs)
        outputs = self.pointwise1(outputs)
        outputs = F.gelu(outputs)
        outputs = self.dropout(outputs)
        outputs = self.norm2(outputs)
        outputs = symmetric_depthwise(self.depthwise2, outputs)
        outputs = self.pointwise2(outputs)
        return F.gelu(outputs + residual)


class PairCNNHead(nn.Module):
    def __init__(self, input_dim, rank=32, channels=32, num_bins=8, dropout=0.1, dilations=(1, 2, 4)):
        super().__init__()
        if num_bins != 8:
            raise ValueError("The locked evaluation expects 8 distance bins")
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        self.channels = int(channels)
        self.num_bins = int(num_bins)
        self.dropout_probability = float(dropout)
        self.dilations = tuple(int(value) for value in dilations)
        self.residue_projection = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.rank),
            nn.GELU(),
            nn.Linear(self.rank, self.rank),
            nn.GELU(),
        )
        self.input_projection = nn.Conv2d(2 * self.rank + POSITION_DIM, self.channels, 1)
        self.blocks = nn.Sequential(*[
            DepthwiseResidualBlock(self.channels, dilation, self.dropout_probability)
            for dilation in self.dilations
        ])
        self.output_projection = nn.Conv2d(self.channels, self.num_bins, 1)
        self.register_buffer("position_centers", torch.tensor(POSITION_CENTERS), persistent=False)
        self.register_buffer("position_widths", torch.tensor(POSITION_WIDTHS), persistent=False)

    def config(self):
        return {
            "architecture": "pair_cnn_depthwise",
            "input_dim": self.input_dim,
            "rank": self.rank,
            "channels": self.channels,
            "num_bins": self.num_bins,
            "dropout": self.dropout_probability,
            "dilations": list(self.dilations),
        }

    def position_features(self, length, device, dtype):
        positions = torch.arange(length, device=device)
        separation = (positions[:, None] - positions[None, :]).abs().to(dtype)
        scaled = separation[:, :, None]
        radial = torch.exp(-0.5 * ((scaled - self.position_centers) / self.position_widths) ** 2)
        logarithmic = torch.log1p(separation) / math.log1p(128.0)
        linear = separation / 128.0
        return torch.cat([logarithmic[:, :, None], linear[:, :, None], radial], dim=2)

    def forward(self, embeddings):
        if embeddings.ndim != 2 or embeddings.shape[1] != self.input_dim:
            raise ValueError("Invalid residue embedding shape")
        length = embeddings.shape[0]
        projected = self.residue_projection(embeddings)
        product = projected[:, None, :] * projected[None, :, :]
        difference = torch.abs(projected[:, None, :] - projected[None, :, :])
        position = self.position_features(length, embeddings.device, embeddings.dtype)
        features = torch.cat([product, difference, position], dim=2)
        features = features.permute(2, 0, 1).unsqueeze(0)
        outputs = self.input_projection(features)
        outputs = self.blocks(outputs)
        logits = self.output_projection(outputs).squeeze(0)
        return 0.5 * (logits + logits.transpose(1, 2))

    def forward_pairs(self, embeddings, first, second):
        logits = self.forward(embeddings)
        return logits[:, first, second].transpose(0, 1)

    def count_parameters(self):
        return int(sum(parameter.numel() for parameter in self.parameters()))


def save_head_v2(head, metadata, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "pair_cnn_depthwise",
        "config": head.config(),
        "state_dict": head.state_dict(),
        "metadata": metadata,
    }, destination)


def load_head_v2(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("architecture") != "pair_cnn_depthwise":
        raise ValueError("Unsupported V2 architecture")
    config = dict(payload["config"])
    config.pop("architecture", None)
    head = PairCNNHead(**config)
    head.load_state_dict(payload["state_dict"])
    head.eval()
    return head, payload["metadata"]
