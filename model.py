import math
from pathlib import Path

import torch
from torch import nn

POSITION_CENTERS = (6.0, 12.0, 24.0, 48.0, 96.0)
POSITION_WIDTHS = (3.0, 6.0, 12.0, 24.0, 48.0)
POSITION_DIM = 2 + len(POSITION_CENTERS)


class DistogramHead(nn.Module):
    def __init__(self, input_dim, rank=48, hidden_dim=64, num_bins=8, dropout=0.1):
        super().__init__()
        if num_bins != 8:
            raise ValueError("The locked evaluation expects 8 distance bins")
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        self.hidden_dim = int(hidden_dim)
        self.num_bins = int(num_bins)
        self.dropout_probability = float(dropout)
        self.residue_projection = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.rank),
            nn.GELU(),
            nn.Linear(self.rank, self.rank),
            nn.GELU(),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * self.rank + POSITION_DIM, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_probability),
            nn.Linear(self.hidden_dim, self.num_bins),
        )
        self.register_buffer("position_centers", torch.tensor(POSITION_CENTERS), persistent=False)
        self.register_buffer("position_widths", torch.tensor(POSITION_WIDTHS), persistent=False)

    def config(self):
        return {
            "input_dim": self.input_dim,
            "rank": self.rank,
            "hidden_dim": self.hidden_dim,
            "num_bins": self.num_bins,
            "dropout": self.dropout_probability,
        }

    def position_features(self, first, second):
        separation = (second - first).to(self.position_centers.dtype)
        scaled = separation[:, None]
        radial = torch.exp(-0.5 * ((scaled - self.position_centers) / self.position_widths) ** 2)
        logarithmic = torch.log1p(separation) / math.log1p(128.0)
        linear = separation / 128.0
        return torch.cat([logarithmic[:, None], linear[:, None], radial], dim=1)

    def forward(self, embeddings, first, second):
        if embeddings.ndim != 2 or embeddings.shape[1] != self.input_dim:
            raise ValueError("Invalid residue embedding shape")
        projected = self.residue_projection(embeddings)
        first_projected = projected[first]
        second_projected = projected[second]
        pair_features = torch.cat([
            first_projected * second_projected,
            torch.abs(first_projected - second_projected),
            self.position_features(first, second),
        ], dim=1)
        return self.pair_mlp(pair_features)

    def count_parameters(self):
        return int(sum(parameter.numel() for parameter in self.parameters()))


def save_head(head, metadata, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": head.config(),
        "state_dict": head.state_dict(),
        "metadata": metadata,
    }, destination)


def load_head(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    head = DistogramHead(**payload["config"])
    head.load_state_dict(payload["state_dict"])
    head.eval()
    return head, payload["metadata"]
