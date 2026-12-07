"""Small character-level CTC acoustic model."""

from __future__ import annotations

import torch
from torch import nn

from .text import VOCAB


class CharCTC(nn.Module):
    def __init__(self, n_mels: int = 80, hidden: int = 192, gru_layers: int = 2):
        super().__init__()
        self.n_mels = n_mels
        self.hidden = hidden
        self.gru_layers = gru_layers
        self.conv1 = nn.Conv1d(n_mels, hidden, kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden * 2, len(VOCAB))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (B, T, n_mels) -> log-probs (B, T_out, vocab)."""
        x = x.transpose(1, 2)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.transpose(1, 2)
        out, _ = self.gru(x)
        out = self.fc(out)
        return torch.log_softmax(out, dim=-1)

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.div(lengths + 1, 2, rounding_mode="floor")


def build_model() -> CharCTC:
    return CharCTC()


def save_checkpoint(path, model: CharCTC, extra: dict) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "n_mels": model.n_mels,
                "hidden": model.hidden,
                "gru_layers": model.gru_layers,
            },
            "vocab": VOCAB,
            **extra,
        },
        path,
    )


def load_checkpoint(path, device: torch.device) -> tuple[CharCTC, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = CharCTC(
        n_mels=cfg.get("n_mels", 80),
        hidden=cfg.get("hidden", 192),
        gru_layers=cfg.get("gru_layers", 2),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
