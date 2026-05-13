"""
Lightweight Safety Module for VLN candidate reranking.

Architecture:
  CandidateEncoder (MLP, hidden_dim=256)
  ├── FailHead   → P_fail(g) ∈ [0,1]   (binary BCE)
  └── PairHead   → scalar s_g            (ranking: P(i>j) = σ(s_i - s_j))

Inference: gated intervention — only overrides base policy when:
  entropy > θ_ent  OR  top1-top2 margin < θ_mar  OR  P_fail(top1) > θ_fail.

Final score (when gate=True):
  log_softmax(base)_i + λ_fail·log(1-P_fail_i) + λ_pair·s_norm_i - visit_penalty_i

Ablation switches (cfg.ablation):
  'full'      — fail + pair losses, gated inference
  'fail_only' — fail loss only, fail-term only at inference
  'pair_only' — pair loss only, pair-term only at inference
  'gated'     — full losses; eval logs gate stats separately

Eval modes for closed-loop (cfg.eval_mode):
  'A_base_only'   — skip safety module entirely, return base_logits unchanged
  'B_oracle'      — full safety (fail+pair+anti-loop) with oracle step2 features
  'C_no_step2'    — full safety with zeroed step2 features (no-step2 checkpoint)
  'D_fail_only'   — only fail penalty in final score
  'E_fail_pair'   — fail + pair (no anti-loop)
  'F_full'        — fail + pair + anti-loop  (default)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyModuleConfig:
    # Encoder dims
    vis_dim:    int   = 512   # auto-detected from dataset (768 for BERT-based)
    instr_dim:  int   = 0     # 0 = no instruction feature in oracle training
    geo_dim:    int   = 7
    hidden_dim: int   = 256
    dropout:    float = 0.1

    # Multi-task loss weights
    w_fail:        float = 1.0
    w_pair_strong: float = 0.3
    w_pair_weak:   float = 0.1
    # Positive-class weight for fail BCE (set to n_nonfail/n_fail to balance)
    fail_pos_weight: float = 1.0

    # Ablation: 'full' | 'fail_only' | 'pair_only' | 'gated'
    ablation: str = 'full'

    # Eval mode for closed-loop evaluation (overrides ablation at inference)
    # 'F_full' = fail + pair + anti-loop (default)
    eval_mode: str = 'F_full'

    # Gating thresholds (inference)
    entropy_threshold:   float = 1.0
    margin_threshold:    float = 0.5
    fail_prob_threshold: float = 0.7

    # Final score λ
    lambda_fail: float = 0.5
    lambda_pair: float = 0.1

    # Anti-loop penalties (applied inside gated score when eval_mode includes anti-loop)
    lambda_visit:     float = 0.3   # penalty per visit count of candidate vp
    lambda_backtrack: float = 0.7   # extra penalty if candidate vp == previous vp


# ─────────────────────────────────────────────────────────────────────────────
# Visit Penalty Tracker  (stateful, per-episode, not a nn.Module)
# ─────────────────────────────────────────────────────────────────────────────

class VisitPenaltyTracker:
    """
    Per-episode visit-history tracker for anti-loop reranking penalty.

    Maintains:
      - visit_counts[vp]  — how many times each viewpoint has been visited
      - prev_vp           — the viewpoint chosen at the previous timestep
      - history           — ordered list of visited viewpoints

    Usage in eval loop:
      tracker = VisitPenaltyTracker(lambda_visit=0.3, lambda_backtrack=0.7)
      tracker.reset()
      for each step:
          penalty_tensor = tracker.penalty_tensor(candidate_vps, device)
          result = safety_module.rerank(..., visit_penalties=penalty_tensor)
          chosen_vp = candidate_vps[result['final_scores'].argmax()]
          tracker.step(chosen_vp)
    """

    def __init__(self, lambda_visit: float = 0.3, lambda_backtrack: float = 0.7):
        self.lambda_visit     = lambda_visit
        self.lambda_backtrack = lambda_backtrack
        self._visit_counts    = {}   # vp_id -> int
        self._prev_vp         = None
        self._history         = []   # ordered vp_id list

    def reset(self):
        self._visit_counts = {}
        self._prev_vp      = None
        self._history      = []

    def step(self, vp_id):
        """Record that vp_id was chosen at this timestep."""
        self._visit_counts[vp_id] = self._visit_counts.get(vp_id, 0) + 1
        self._history.append(vp_id)
        self._prev_vp = vp_id

    def penalty_tensor(
        self,
        candidate_vps: List[Optional[str]],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Returns (K,) float tensor of penalties for each candidate vp.
        Padding slots (None) get 0.0.
        """
        vals = []
        for vp in candidate_vps:
            if vp is None:
                vals.append(0.0)
                continue
            p = self.lambda_visit * float(self._visit_counts.get(vp, 0))
            if vp == self._prev_vp:
                p += self.lambda_backtrack
            vals.append(p)
        return torch.tensor(vals, dtype=torch.float, device=device)

    # ── oscillation stats ─────────────────────────────────────────────────────

    @property
    def visit_counts(self):
        return dict(self._visit_counts)

    @property
    def prev_vp(self):
        return self._prev_vp

    @property
    def history(self):
        return list(self._history)

    @property
    def unique_vp_count(self):
        return len(self._visit_counts)

    @property
    def repeated_vp_ratio(self):
        n = len(self._history)
        if n == 0:
            return 0.0
        return 1.0 - self.unique_vp_count / n

    @property
    def max_revisit_count(self):
        return max(self._visit_counts.values()) if self._visit_counts else 0

    @property
    def aba_oscillation_count(self):
        """Count A-B-A ping-pong patterns in history."""
        h = self._history
        return sum(1 for i in range(len(h) - 2) if h[i] == h[i + 2])


# ─────────────────────────────────────────────────────────────────────────────
# Sub-modules
# ─────────────────────────────────────────────────────────────────────────────

class CandidateEncoder(nn.Module):
    """MLP fusing visual (step1, step2, delta) + geometry + scalar features."""

    def __init__(self, cfg: SafetyModuleConfig):
        super().__init__()
        in_dim = (
            3 * cfg.vis_dim    # step1 + step2 + delta
            + cfg.instr_dim    # optional instruction feature
            + cfg.geo_dim      # pos_fts
            + 2                # logit_z  +  normalised rank
        )
        self.has_instr = cfg.instr_dim > 0
        self.instr_dim = cfg.instr_dim
        # Single hidden layer keeps param count tiny; two LayerNorms stabilise.
        mid = max(in_dim // 2, cfg.hidden_dim * 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.LayerNorm(mid),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(mid, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        step1:   torch.Tensor,          # (..., vis_dim)
        step2:   torch.Tensor,          # (..., vis_dim)
        delta:   torch.Tensor,          # (..., vis_dim)  step2 - step1
        logit_z: torch.Tensor,          # (..., 1)
        rank:    torch.Tensor,          # (..., 1)  normalised to [0,1]
        geo:     torch.Tensor,          # (..., geo_dim)
        instr:   Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [step1, step2, delta]
        if self.has_instr:
            if instr is not None:
                parts.append(instr)
            else:
                parts.append(torch.zeros(
                    *step1.shape[:-1], self.instr_dim,
                    device=step1.device, dtype=step1.dtype,
                ))
        parts += [geo, logit_z, rank]
        return self.net(torch.cat(parts, dim=-1))


class FailHead(nn.Module):
    """Binary head: P(FAIL | candidate).  Returns pre-sigmoid logit."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.net(v).squeeze(-1)   # (...,)


class PairHead(nn.Module):
    """Scalar ranking head.  P(i > j) = σ(s_i - s_j) — anti-symmetry guaranteed."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.net(v).squeeze(-1)   # (...,)


# ─────────────────────────────────────────────────────────────────────────────
# Safety Module
# ─────────────────────────────────────────────────────────────────────────────

class SafetyModule(nn.Module):

    def __init__(self, cfg: SafetyModuleConfig):
        super().__init__()
        self.cfg       = cfg
        self.encoder   = CandidateEncoder(cfg)
        self.fail_head = FailHead(cfg.hidden_dim, cfg.dropout)
        self.pair_head = PairHead(cfg.hidden_dim, cfg.dropout)

    # ── encode ────────────────────────────────────────────────────────────────

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns V_g (B, K, hidden_dim)."""
        return self.encoder(
            step1   = batch['step1_feats'],              # (B, K, vis_dim)
            step2   = batch['step2_feats'],
            delta   = batch['delta_feats'],
            logit_z = batch['logit_z'].unsqueeze(-1),    # (B, K, 1)
            rank    = batch['rank'].unsqueeze(-1),
            geo     = batch['geo'],                      # (B, K, geo_dim)
            instr   = batch.get('instr'),                # (B, K, instr_dim) | None
        )

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        v = self.encode(batch)
        return {
            'fail_logit': self.fail_head(v),   # (B, K)
            'pair_score': self.pair_head(v),   # (B, K)
            'v':          v,
        }

    # ── loss ──────────────────────────────────────────────────────────────────

    def compute_loss(
        self,
        out:   Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        cfg      = self.cfg
        ablation = cfg.ablation
        mask     = batch['mask']           # (B, K) bool
        fail_gt  = batch['fail_labels']    # (B, K) long  1=FAIL 0=NON-FAIL -1=ignore
        pair_i   = batch['pair_i']         # (B, P) long  -1=padding
        pair_j   = batch['pair_j']
        pair_gt  = batch['pair_gt']        # (B, P) float 1 = i better
        pair_wt  = batch['pair_weight']    # (B, P) float 1.0 strong / 0.3 weak
        pair_mask = batch['pair_mask']     # (B, P) bool

        losses: Dict[str, torch.Tensor] = {}
        zero = out['fail_logit'].sum() * 0.0

        # ── fail BCE ─────────────────────────────────────────────────────────
        if ablation in ('full', 'fail_only', 'gated'):
            valid = mask & (fail_gt >= 0)
            if valid.any():
                pw = torch.tensor(
                    cfg.fail_pos_weight, dtype=torch.float,
                    device=out['fail_logit'].device,
                )
                losses['fail'] = F.binary_cross_entropy_with_logits(
                    out['fail_logit'][valid],
                    fail_gt[valid].float(),
                    pos_weight=pw,
                )
            else:
                losses['fail'] = zero

        # ── pairwise ranking loss ─────────────────────────────────────────────
        if ablation in ('full', 'pair_only', 'gated'):
            if pair_mask.any():
                scores  = out['pair_score']                         # (B, K)
                s_i     = scores.gather(1, pair_i.clamp(min=0))    # (B, P)
                s_j     = scores.gather(1, pair_j.clamp(min=0))
                lp      = s_i - s_j                                 # logit P(i > j)

                strong  = pair_mask & (pair_wt >= 0.9)
                weak    = pair_mask & ~strong

                def _bce(logits, gt, m):
                    if not m.any():
                        return zero
                    return F.binary_cross_entropy_with_logits(logits[m], gt[m])

                losses['pair_strong'] = _bce(lp, pair_gt, strong)
                losses['pair_weak']   = _bce(lp, pair_gt, weak)
            else:
                losses['pair_strong'] = zero
                losses['pair_weak']   = zero

        # ── total ─────────────────────────────────────────────────────────────
        total = zero
        if 'fail'        in losses: total = total + cfg.w_fail        * losses['fail']
        if 'pair_strong' in losses: total = total + cfg.w_pair_strong * losses['pair_strong']
        if 'pair_weak'   in losses: total = total + cfg.w_pair_weak   * losses['pair_weak']
        losses['total'] = total
        return losses

    # ── gated inference ───────────────────────────────────────────────────────

    @torch.no_grad()
    def rerank(
        self,
        base_logits:     torch.Tensor,               # (B, K) ghost logits
        batch:           Dict[str, torch.Tensor],
        lambda_fail:     Optional[float] = None,
        lambda_pair:     Optional[float] = None,
        visit_penalties: Optional[torch.Tensor] = None,  # (B, K) or (K,)
        eval_mode:       Optional[str]  = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Gated safety intervention.

        eval_mode overrides cfg.eval_mode for this call:
          'A_base_only'  — return base_logits unchanged
          'D_fail_only'  — gate + fail term only
          'E_fail_pair'  — gate + fail + pair (no anti-loop)
          'F_full'       — gate + fail + pair + visit_penalties  (default)

        When gate=True:
          score_i = log_softmax(base)_i
                  + λ_fail·log(1−P_fail_i+ε)      [if mode in D,E,F]
                  + λ_pair·s_norm_i                [if mode in E,F]
                  − visit_penalty_i                [if mode=F and visit_penalties given]
        When gate=False:
          score_i = base_logits_i  (unchanged)

        Returns:
          final_scores, gate, fail_prob, pair_score, entropy, margin, top1_fail,
          visit_pen_applied (bool), gate_activated (bool scalar)
        """
        cfg  = self.cfg
        mode = eval_mode if eval_mode is not None else cfg.eval_mode
        eps  = 1e-6
        mask = batch['mask']                                          # (B, K)

        # ── mode A: skip entirely ─────────────────────────────────────────────
        if mode == 'A_base_only':
            bl_m     = base_logits.masked_fill(~mask, -1e9)
            probs    = F.softmax(bl_m, dim=-1)
            entropy  = -(probs * (probs + eps).log()).sum(-1)
            srt      = bl_m.sort(dim=-1, descending=True).values
            margin   = srt[:, 0] - srt[:, 1]
            B        = base_logits.shape[0]
            return {
                'final_scores':      base_logits,
                'gate':              torch.zeros(B, dtype=torch.bool, device=base_logits.device),
                'fail_prob':         torch.zeros_like(base_logits),
                'pair_score':        torch.zeros_like(base_logits),
                'entropy':           entropy,
                'margin':            margin,
                'top1_fail':         torch.zeros(B, device=base_logits.device),
                'visit_pen_applied': False,
            }

        lf = cfg.lambda_fail if lambda_fail is None else lambda_fail
        lp = cfg.lambda_pair if lambda_pair is None else lambda_pair

        out        = self.forward(batch)
        fail_prob  = torch.sigmoid(out['fail_logit'])                 # (B, K)
        pair_score = out['pair_score']                                # (B, K)

        # ── gating condition ─────────────────────────────────────────────────
        bl_masked  = base_logits.masked_fill(~mask, -1e9)
        probs      = F.softmax(bl_masked, dim=-1)
        entropy    = -(probs * (probs + eps).log()).sum(-1)           # (B,)

        srt_logits = bl_masked.sort(dim=-1, descending=True).values
        # Guard: when K=1 there is no second candidate → margin is undefined;
        # treat as large margin (0.0 gap keeps gate inactive for this criterion).
        if srt_logits.size(1) >= 2:
            margin = srt_logits[:, 0] - srt_logits[:, 1]             # (B,)
        else:
            margin = torch.zeros(srt_logits.size(0), device=srt_logits.device)

        top1_idx   = bl_masked.argmax(dim=-1)                         # (B,)
        top1_fail  = fail_prob.gather(1, top1_idx.unsqueeze(1)).squeeze(1)

        gate = (
            (entropy   > cfg.entropy_threshold)  |
            (margin    < cfg.margin_threshold)    |
            (top1_fail > cfg.fail_prob_threshold)
        )

        # ── final score components ────────────────────────────────────────────
        base_lsm = F.log_softmax(base_logits, dim=-1)

        use_fail = mode in ('D_fail_only', 'E_fail_pair', 'F_full')
        use_pair = mode in ('E_fail_pair', 'F_full')
        use_vis  = mode == 'F_full' and visit_penalties is not None

        safety_score = base_lsm.clone()
        if use_fail:
            safety_score = safety_score + lf * (1.0 - fail_prob + eps).log()
        if use_pair:
            ps_min      = pair_score.min(-1, keepdim=True).values
            ps_max      = pair_score.max(-1, keepdim=True).values
            pair_norm   = (pair_score - ps_min) / (ps_max - ps_min + eps)
            safety_score = safety_score + lp * pair_norm
        if use_vis:
            pen = visit_penalties
            if pen.dim() == 1:                    # (K,) → broadcast over batch
                pen = pen.unsqueeze(0)
            safety_score = safety_score - pen

        gate_exp = gate.unsqueeze(1).expand_as(safety_score)
        final    = torch.where(gate_exp, safety_score, base_logits)

        return {
            'final_scores':      final,
            'gate':              gate,
            'fail_prob':         fail_prob,
            'pair_score':        pair_score,
            'entropy':           entropy,
            'margin':            margin,
            'top1_fail':         top1_fail,
            'visit_pen_applied': use_vis,
        }
