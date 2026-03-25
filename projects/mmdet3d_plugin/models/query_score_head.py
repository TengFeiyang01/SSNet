from typing import Optional

import torch
import torch.nn as nn
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

__all__ = ["QueryScoreHead"]


@PLUGIN_LAYERS.register_module()
class QueryScoreHead(nn.Module):
    """Per-query quality scoring.

    Input:
        query_feat: [B, Nq, C]
    Output:
        score: [B, Nq, 1] (logits)
        weight: [B, Nq, 1] (sigmoid(score))
    """

    def __init__(
        self,
        embed_dims: int,
        hidden_dims: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dims = hidden_dims or embed_dims
        self.net = nn.Sequential(
            nn.Linear(embed_dims, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, 1),
        )

    def forward(self, query_feat: torch.Tensor):
        # query_feat: [B, Nq, C]
        score = self.net(query_feat)
        weight = score.sigmoid()
        return score, weight

