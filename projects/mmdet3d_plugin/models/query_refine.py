from typing import Optional

import torch
import torch.nn as nn
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

__all__ = ["QueryRefineLayer"]


@PLUGIN_LAYERS.register_module()
class QueryRefineLayer(nn.Module):
    """Enhance query features via gated residual MLP or self-attention.

    Input:
        query_feat: [B, Nq, C]
        weight: [B, Nq, 1]
    Output:
        refined_query: [B, Nq, C]
    """

    def __init__(
        self,
        embed_dims: int,
        hidden_dims: Optional[int] = None,
        dropout: float = 0.0,
        use_attention: bool = False,
        num_heads: int = 8,
    ):
        super().__init__()
        hidden_dims = hidden_dims or embed_dims * 2
        self.use_attention = bool(use_attention)
        self.norm = nn.LayerNorm(embed_dims)
        if self.use_attention:
            self.attn = nn.MultiheadAttention(
                embed_dims,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dims, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, embed_dims),
        )

    def forward(self, query_feat: torch.Tensor, weight: torch.Tensor):
        assert weight.dim() == 3 and weight.size(-1) == 1

        x = self.norm(query_feat)
        if self.use_attention:
            # Self-attention across queries to strengthen context.
            attn_out, _ = self.attn(x, x, x, need_weights=False)
            x = x + self.attn_dropout(attn_out)

        refined = query_feat + self.mlp(x) * weight
        return refined

