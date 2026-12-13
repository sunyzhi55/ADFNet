from __future__ import annotations

import torch
from torch import nn


class ADFNetLoss(nn.Module):
    """主任务二元交叉熵损失（疲劳 / 警觉二分类）。"""

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bce_loss = self.bce(outputs["vigilance_logit"], labels)
        return {
            "loss": bce_loss,
            "bce": bce_loss.detach(),
        }
