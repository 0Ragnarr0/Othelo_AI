from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


class OthelloNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.policy_head = nn.Sequential(
            nn.Conv2d(64, 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * 8 * 8, 64),
        )

        self.value_head = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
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
    model.load_state_dict(state_dict)
    metadata = payload.get("metadata", {})
    return metadata
