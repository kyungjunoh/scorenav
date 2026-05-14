from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoringHead(nn.Module):
    """Ghost candidate scorer: [ghost_etp, txt_mean, extra_feats] → ranking logit (MLP)."""

    def __init__(self, txt_dim=768, etp_dim=768, hidden_dim=256,
                 dropout=0.1, extra_feat_dim=7, **kwargs):
        super().__init__()
        self.extra_feat_dim = int(extra_feat_dim)
        in_dim = etp_dim + txt_dim + self.extra_feat_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        txt_embeds:   torch.Tensor,                   # (K, L, txt_dim)
        txt_masks:    torch.Tensor,                   # (K, L)
        ghost_etp:    Optional[torch.Tensor] = None,  # (K, etp_dim)
        extra_feats:  Optional[torch.Tensor] = None,  # (K, extra_feat_dim)
        **kwargs,
    ) -> torch.Tensor:
        mask = txt_masks.bool().unsqueeze(-1).float()
        txt_mean = (txt_embeds * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        parts = [ghost_etp, txt_mean]
        if self.extra_feat_dim > 0 and extra_feats is not None:
            parts.append(extra_feats.float())
        x = torch.cat(parts, dim=-1)
        return self.mlp(x).squeeze(-1)                # (K,)

    @staticmethod
    def kl_ranking_loss(pred, delta, t_target=1.0, t_pred=1.0, eps=1e-6):
        """KL divergence ranking loss over K ghost candidates.

        pred:  (K,) — SH raw outputs
        delta: (K,) — oracle delta nDTW
        """
        med = delta.median()
        mad = (delta - med).abs().median().clamp(min=1e-6)
        delta_z = (delta - med) / (1.4826 * mad + eps)
        target_prob  = F.softmax(delta_z / t_target, dim=0)
        pred_logprob = F.log_softmax(pred / t_pred, dim=0)
        return F.kl_div(pred_logprob, target_prob, reduction='sum')
