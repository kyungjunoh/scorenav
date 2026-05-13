from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoringHead(nn.Module):
    """Ghost candidate scorer: [ghost_etp, txt_mean, extra_feats] → delta-nDTW (MLP)."""

    def __init__(self, txt_dim=768, etp_dim=768, hidden_dim=256,
                 dropout=0.1, extra_feat_dim=8, **kwargs):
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
        txt_embeds:   torch.Tensor,                   # (B, L, txt_dim)
        txt_masks:    torch.Tensor,                   # (B, L)
        ghost_etp:    Optional[torch.Tensor] = None,  # (B, etp_dim)
        extra_feats:  Optional[torch.Tensor] = None,  # (B, extra_feat_dim)
        **kwargs,
    ) -> torch.Tensor:
        # mean-pool txt with mask
        mask = txt_masks.bool().unsqueeze(-1).float()          # (B, L, 1)
        txt_mean = (txt_embeds * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # (B, D)

        parts = [ghost_etp, txt_mean]
        if self.extra_feat_dim > 0 and extra_feats is not None:
            parts.append(extra_feats.float())
        x = torch.cat(parts, dim=-1)
        return self.mlp(x).squeeze(-1)                         # (B,)

    def compute_loss(self, pred_logit, target_score):
        return F.mse_loss(pred_logit, target_score)

    @staticmethod
    def stats(pred_logit, target_score):
        p = pred_logit.detach().flatten().float().cpu().numpy()
        r = target_score.detach().flatten().float().cpu().numpy()
        pearson = spearman = 0.0
        if p.size > 1 and r.size > 1:
            from scipy.stats import spearmanr
            pearson = float(np.corrcoef(p, r)[0, 1])
            if not np.isfinite(pearson):
                pearson = 0.0
            spearman = float(spearmanr(p, r).correlation)
            if not np.isfinite(spearman):
                spearman = 0.0
        return {
            "sh_pred_ndtw_mean":     float(p.mean()) if p.size else 0.0,
            "sh_pred_ndtw_std":      float(p.std())  if p.size else 0.0,
            "sh_real_ndtw_mean":     float(r.mean()) if r.size else 0.0,
            "sh_real_ndtw_std":      float(r.std())  if r.size else 0.0,
            "sh_ndtw_corr_spearman": spearman,
            "sh_ndtw_corr_pearson":  pearson,
        }
