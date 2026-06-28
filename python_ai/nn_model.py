from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


def autocast_context(device: torch.device):
    """bfloat16 autocast on CUDA (full tensor-core rate on Ada/Ampere, and needs
    no GradScaler). No-op on CPU or when OTHELLO_AMP=0."""
    if device.type == "cuda" and os.environ.get("OTHELLO_AMP", "1") == "1":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: lets the network re-weight feature channels
    based on global board context (used by KataGo / Leela Chess Zero)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))               # global average pool -> (b, c)
        s = self.fc(s).view(b, c, 1, 1)      # channel weights in [0, 1]
        return x * s


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return self.relu(x + h)


class OthelloNet(nn.Module):
    # --- Capacity dials: override per-GPU via env vars OTHELLO_FILTERS / OTHELLO_BLOCKS ---
    # 256 x 20 is full AlphaZero scale (~25M params). Good starting points:
    #   strong GPU (A100/H100/4090): 256 x 20
    #   mid GPU (A5000/3090/L4):      192 x 12
    #   quick experiments:            128 x 8
    # NOTE: the same values must be used for training AND inference, so the
    # checkpoint matches the architecture. Env vars keep both consistent.
    NUM_FILTERS = int(os.environ.get("OTHELLO_FILTERS", "256"))
    NUM_BLOCKS = int(os.environ.get("OTHELLO_BLOCKS", "20"))
    POLICY_CHANNELS = 32
    VALUE_CHANNELS = 32
    VALUE_HIDDEN = 256

    def __init__(self) -> None:
        super().__init__()
        f = self.NUM_FILTERS

        self.stem = nn.Sequential(
            nn.Conv2d(3, f, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(*[ResBlock(f) for _ in range(self.NUM_BLOCKS)])

        # Policy head: richer 1x1 projection -> per-square logits.
        pc = self.POLICY_CHANNELS
        self.policy_head = nn.Sequential(
            nn.Conv2d(f, pc, kernel_size=1, bias=False),
            nn.BatchNorm2d(pc),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(pc * 8 * 8, 64),
        )

        # Value head: wider projection + larger hidden layer.
        vc = self.VALUE_CHANNELS
        self.value_head = nn.Sequential(
            nn.Conv2d(f, vc, kernel_size=1, bias=False),
            nn.BatchNorm2d(vc),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(vc * 8 * 8, self.VALUE_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Linear(self.VALUE_HIDDEN, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.res_blocks(h)
        policy_logits = self.policy_head(h)
        value = self.value_head(h)
        return policy_logits, value


def create_model(device: torch.device) -> OthelloNet:
    model = OthelloNet()
    model.to(device)
    return model


def save_model(path: Path, model: OthelloNet, metadata: Dict[str, Any] | None = None) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_model(path: Path, model: OthelloNet, device: torch.device) -> Dict[str, Any]:
    if not path.exists():
        return {}

    payload = torch.load(str(path), map_location=device)
    state_dict = payload.get("state_dict", payload)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        print("WARNING: saved weights are incompatible with the new architecture - starting with fresh weights.")
        return {}
    metadata = payload.get("metadata", {})
    return metadata
