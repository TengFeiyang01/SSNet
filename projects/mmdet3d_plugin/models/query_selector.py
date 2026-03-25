import torch
import torch.nn as nn
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

__all__ = ["QuerySelector"]


@PLUGIN_LAYERS.register_module()
class QuerySelector(nn.Module):
    """Select key queries via soft re-weighting (train) or top-k masking (test).

    This module does *not* change tensor shapes; it only produces weights
    used to re-scale query features so the rest of Sparse4Dv3 can remain intact.
    """

    def __init__(
        self,
        topk: int,
        train_mode: str = "soft",
        test_mode: str = "hard",
    ):
        super().__init__()
        assert train_mode in ["soft", "hard"], "train_mode must be soft/hard"
        assert test_mode in ["soft", "hard"], "test_mode must be soft/hard"
        self.topk = int(topk)
        self.train_mode = train_mode
        self.test_mode = test_mode

    def forward(
        self,
        query_feat: torch.Tensor,
        score: torch.Tensor,
        weight: torch.Tensor,
        mode: str,
    ):
        # query_feat/score/weight: [B, Nq, ...]
        assert score.dim() == 3 and score.size(-1) == 1
        assert weight.shape == score.shape

        if mode == "train":
            chosen = self.train_mode
        elif mode == "test":
            chosen = self.test_mode
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if chosen == "soft":
            out_weight = weight
        else:
            k = min(self.topk, score.shape[1])
            # topk indices by raw logits score
            topk_idx = torch.topk(score.squeeze(-1), k, dim=1).indices
            mask = torch.zeros_like(score, dtype=score.dtype)
            mask.scatter_(1, topk_idx[:, :, None], 1.0)
            out_weight = weight * mask

        selected_query = query_feat * out_weight
        return selected_query, out_weight, None

