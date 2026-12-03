from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: Sequence[float],
        gamma: float = 2.0,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            ignore_index=self.ignore_index,
        )
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        probs = torch.exp(-ce)
        alpha = self.alpha.to(logits.device)[targets[valid]]
        loss = alpha * (1.0 - probs[valid]).pow(self.gamma) * ce[valid]
        return loss.mean()
