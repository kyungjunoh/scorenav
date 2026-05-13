"""
Stage A: Spearman-guided graph-only rollout reranker.

At test-time, for each navigation step:
  1. Pick top-K ghost candidates from base logits.
  2. For each candidate, run T imagined steps on the existing graph
     (no new observations generated).
  3. At each imagined step, extract the action-query's instruction
     attention position (soft expectation over token positions).
  4. Compute trajectory-level Spearman between [1,...,L] and the
     attention-position sequence.
  5. Normalize with robust z-score + tanh, add as bounded bonus.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from scipy.stats import spearmanr as _spearmanr


@dataclass
class WorldModelRerankerConfig:
    # Rollout budget
    num_rollouts_total: int = 8
    root_topk: int = 8
    horizon: int = 3

    # Bonus fusion
    lambda_fusion: float = 0.25
    tau_s: float = 2.0
    score_norm: str = "zscore_tanh"   # zscore_tanh | percentile | minmax
    score_mode: str = "spearman"      # spearman | ndtw

    # Action-query position signal
    use_expectation_peak: bool = True   # True = peak token position
    first_action_agg: str = "max"       # reserved for multi-sample agg

    # Continuation policy
    rollout_action_mode: str = "sample"   # argmax | sample
    rollout_temperature: float = 1.0
    rollout_topk: int = 0               # top-k sampling (0 = off)
    rollout_epsilon: float = 0.0        # epsilon-greedy
    rollout_mc_dropout: str = "none"
    rollout_logit_noise_std: float = 0.0
    rollout_logit_topk: int = 0         # alias kept for compat
    root_sample_replacement: bool = False
    actual_forward_preview: bool = False

    # Ghost handling
    consume_ghost: bool = True          # mark chosen ghost as visited in imagined state

    # Debug overrides
    debug_force_bonus: bool = False
    debug_force_action: int = 1
    debug_force_value: float = 1.0


@dataclass
class RolloutTrace:
    first_action_idx: int
    action_trace: List[int]
    peak_trace: List[float]
    spearman_raw: float
    spearman_norm: float
    score: float = 0.0
    aux_score: float = 0.0


class WorldModelReranker:
    def __init__(self, cfg: WorldModelRerankerConfig):
        self.cfg = cfg

    # ── instruction-position helpers ──────────────────────────────────────────

    @staticmethod
    def _normalize_cross_attn(cross_attn: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Normalize attention tensors to (B, max_L, T_txt)."""
        if cross_attn is None:
            return None
        if cross_attn.dim() == 4:
            return cross_attn.mean(1)
        return cross_attn

    @staticmethod
    def _flatten_attn_row(attn_row: torch.Tensor) -> torch.Tensor:
        """Reduce unexpected extra attention dims while preserving the token axis."""
        if attn_row.dim() == 1:
            return attn_row
        return attn_row.reshape(-1, attn_row.shape[-1]).mean(0)

    @staticmethod
    def _align_mask(attn_row: torch.Tensor, txt_mask: torch.Tensor) -> torch.Tensor:
        """Align txt_mask length to the attention token axis."""
        txt_len = attn_row.shape[-1]
        if txt_mask.shape[0] == txt_len:
            return txt_mask
        if txt_mask.shape[0] < txt_len:
            pad = torch.zeros(
                txt_len - txt_mask.shape[0],
                device=txt_mask.device,
                dtype=txt_mask.dtype,
            )
            return torch.cat([txt_mask, pad], dim=0)
        return txt_mask[:txt_len]

    @staticmethod
    def _pos_soft(attn_row: torch.Tensor, txt_mask: torch.Tensor) -> float:
        """Soft expected token position: sum(m·w_m) / sum(w_m)."""
        attn_row = WorldModelReranker._flatten_attn_row(attn_row)
        txt_mask = WorldModelReranker._align_mask(attn_row, txt_mask)
        valid_w = attn_row * txt_mask.float()
        total = valid_w.sum()
        if total < 1e-8:
            return 0.0
        pos = torch.arange(len(attn_row), device=attn_row.device, dtype=torch.float32)
        return (valid_w * pos).sum().item() / total.item()

    @staticmethod
    def _pos_peak(attn_row: torch.Tensor, txt_mask: torch.Tensor) -> float:
        """Peak token position (argmax over valid tokens)."""
        attn_row = WorldModelReranker._flatten_attn_row(attn_row)
        txt_mask = WorldModelReranker._align_mask(attn_row, txt_mask)
        masked = attn_row.clone()
        masked[~txt_mask] = -1e9
        return float(masked.argmax().item())

    def _extract_pos(self, attn_row: torch.Tensor, txt_mask: torch.Tensor) -> float:
        if self.cfg.use_expectation_peak:
            return self._pos_peak(attn_row, txt_mask)
        return self._pos_soft(attn_row, txt_mask)

    # ── continuation action selection ────────────────────────────────────────

    def _next_action(self, logits: torch.Tensor) -> int:
        cfg = self.cfg
        if cfg.rollout_logit_noise_std > 0:
            logits = logits + torch.randn_like(logits) * cfg.rollout_logit_noise_std

        if cfg.rollout_action_mode == "argmax":
            return int(logits.argmax().item())

        temp = max(cfg.rollout_temperature, 1e-3)
        probs = torch.softmax(logits / temp, dim=-1)

        k = cfg.rollout_topk or cfg.rollout_logit_topk
        if k > 0:
            k = min(k, len(probs))
            top_vals, top_idxs = torch.topk(probs, k)
            sampled = int(torch.multinomial(top_vals, 1).item())
            return int(top_idxs[sampled].item())

        if cfg.rollout_epsilon > 0 and np.random.random() < cfg.rollout_epsilon:
            valid = (logits > -1e8).nonzero(as_tuple=True)[0]
            if len(valid):
                return int(valid[torch.randint(len(valid), (1,))].item())

        return int(torch.multinomial(probs, 1).item())

    # ── Spearman correlation ──────────────────────────────────────────────────

    @staticmethod
    def _spearman(seq: List[float]) -> float:
        if len(seq) < 2:
            return 0.0
        rho, _ = _spearmanr(range(1, len(seq) + 1), seq)
        return 0.0 if (rho is None or np.isnan(rho)) else float(rho)

    # ── bonus normalization ───────────────────────────────────────────────────

    def _normalize(self, scores: List[float]) -> np.ndarray:
        s = np.array(scores, dtype=np.float32)
        lam, norm = self.cfg.lambda_fusion, self.cfg.score_norm

        if norm in ("zscore_tanh", "zscore"):
            med = float(np.median(s))
            mad = float(np.median(np.abs(s - med)))
            z = (s - med) / (1.4826 * mad + 1e-6)
            return lam * (np.tanh(z / self.cfg.tau_s) if norm == "zscore_tanh" else z)

        if norm == "percentile":
            ranks = np.argsort(np.argsort(s)).astype(np.float32)
            return lam * (ranks / max(len(ranks) - 1, 1) * 2 - 1)

        # minmax fallback
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-8:
            return np.zeros_like(s)
        return lam * (2 * (s - lo) / (hi - lo) - 1)

    # ── main entry point ─────────────────────────────────────────────────────

    def rerank(
        self,
        nav_outs: Dict[str, torch.Tensor],
        txt_ids: torch.Tensor,
        txt_masks: torch.Tensor,
        future_rollout_fn: Optional[Callable],
        policy: Any,
        world_model: Any,
        trainer: Any,
        nav_inputs: Dict,
        gmaps: List,
        cur_vp: List[str],
        cur_pos: List,
        cur_ori: List,
        task_type: Any,
        no_vp_left: List[bool],
        stepk: int,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        B           = len(nav_inputs['gmap_vp_ids'])
        base_logits = nav_outs['global_logits']           # (B, max_L)
        cross_attn  = self._normalize_cross_attn(nav_outs.get('cross_attn_scores'))

        bonus: torch.Tensor = torch.zeros_like(base_logits)
        all_traces: List[List[RolloutTrace]] = [[] for _ in range(B)]

        if cross_attn is None:
            return {
                'reranked_logits': base_logits,
                'wm_bonus': bonus,
                'debug': {'no_attn': True},
                'rollout_traces': all_traces,
            }

        for b in range(B):
            vp_ids = nav_inputs['gmap_vp_ids'][b]

            ghost_idxs = [
                i for i, vp in enumerate(vp_ids)
                if vp is not None and vp.startswith('g')
            ]
            if not ghost_idxs:
                continue

            k = min(cfg.root_topk, len(ghost_idxs))
            g_logits  = base_logits[b, ghost_idxs]
            topk_loc  = torch.topk(g_logits, k).indices.cpu().tolist()
            topk_gidx = [ghost_idxs[i] for i in topk_loc]

            scores: List[float] = []
            traces: List[RolloutTrace] = []

            for g_graph_idx in topk_gidx:
                ghost_vp = vp_ids[g_graph_idx]
                seq:          List[float] = []
                action_trace: List[int]   = [g_graph_idx]

                # ── Step 1: reuse existing cross-attn (no extra forward pass) ──
                u1 = self._extract_pos(cross_attn[b, g_graph_idx], txt_masks[b])
                seq.append(u1)

                # ── Steps 2…T: imagined graph-only rollout ────────────────────
                ndtw_score = 0.0
                if cfg.horizon > 1 and future_rollout_fn is not None:
                    if cfg.actual_forward_preview and hasattr(trainer, "_stagea_actual_forward_step"):
                        preview_state = trainer._stagea_build_actual_preview_state(
                            b_idx=b,
                            nav_inputs=nav_inputs,
                            gmap=gmaps[b],
                            cur_vp=cur_vp[b],
                            cur_pos=cur_pos[b],
                            cur_ori=cur_ori[b],
                            task_type=task_type,
                            stepk=stepk,
                        )
                        next_idx = g_graph_idx
                        for _ in range(cfg.horizon - 1):
                            preview_state = trainer._stagea_actual_forward_step(
                                b_idx=b,
                                state=preview_state,
                                action_idx=next_idx,
                                task_type=task_type,
                            )
                            if preview_state is None:
                                break

                            imag_out = preview_state['nav_outs']
                            i_logits = imag_out['global_logits'][0]
                            i_attn = self._normalize_cross_attn(
                                imag_out.get('cross_attn_scores')
                            )
                            if i_attn is None:
                                break

                            next_idx = self._next_action(i_logits)
                            step_vp_ids = preview_state['nav_inputs']['gmap_vp_ids'][0]
                            if next_idx == 0 or next_idx >= len(step_vp_ids):
                                break
                            next_vp = step_vp_ids[next_idx]
                            if next_vp is None or not next_vp.startswith('g'):
                                break

                            u_tau = self._extract_pos(i_attn[0, next_idx], txt_masks[b])
                            seq.append(u_tau)
                            action_trace.append(next_idx)
                        ndtw_score = float(preview_state.get('local_ndtw', 0.0))
                    else:
                        gmap = gmaps[b]
                        _, front_vp = gmap.front_to_ghost_dist(ghost_vp)
                        imag_vp  = front_vp
                        imag_pos = np.array(gmap.ghost_aug_pos[ghost_vp])
                        imag_ori = cur_ori[b]
                        visited  = {ghost_vp}

                        mc_dropout = (cfg.rollout_mc_dropout != "none")
                        for _ in range(cfg.horizon - 1):
                            imag_out = future_rollout_fn(
                                trainer=trainer,
                                b_idx=b,
                                nav_inputs=nav_inputs,
                                policy=policy,
                                world_model=world_model,
                                gmap=gmap,
                                imag_cur_vp=imag_vp,
                                imag_cur_pos=imag_pos,
                                imag_cur_ori=imag_ori,
                                visited_ghosts=visited,
                                mc_dropout=mc_dropout,
                            )
                            i_logits = imag_out['global_logits'][0]       # (max_L,)
                            i_attn   = self._normalize_cross_attn(
                                imag_out.get('cross_attn_scores')
                            )  # (1, max_L, T)
                            if i_attn is None:
                                break

                            next_idx = self._next_action(i_logits)
                            if next_idx == 0 or next_idx >= len(vp_ids):
                                break
                            next_vp = vp_ids[next_idx]
                            if next_vp is None or not next_vp.startswith('g') or next_vp in visited:
                                break

                            u_tau = self._extract_pos(i_attn[0, next_idx], txt_masks[b])
                            seq.append(u_tau)
                            action_trace.append(next_idx)
                            visited.add(next_vp)

                            _, next_front = gmap.front_to_ghost_dist(next_vp)
                            imag_vp  = next_front
                            imag_pos = np.array(gmap.ghost_aug_pos[next_vp])

                L_i = len(seq)
                rho_raw = self._spearman(seq)
                if cfg.score_mode == "ndtw":
                    s_i = ndtw_score
                else:
                    s_i = rho_raw * min(1.0, L_i / max(cfg.horizon, 1))
                scores.append(s_i)

                traces.append(RolloutTrace(
                    first_action_idx=g_graph_idx,
                    action_trace=action_trace,
                    peak_trace=seq,
                    spearman_raw=rho_raw,
                    spearman_norm=0.0,
                    score=s_i,
                    aux_score=ndtw_score,
                ))

            if len(scores) > 1:
                b_arr = self._normalize(scores)
                for i, g_idx in enumerate(topk_gidx):
                    bonus[b, g_idx] = float(b_arr[i])
                    if i < len(traces):
                        traces[i].spearman_norm = float(b_arr[i])

            # ── inline diagnostics (always printed, remove after debugging) ──
            seq_lens = [len(t.peak_trace) for t in traces]
            rhos     = [round(t.spearman_raw, 4) for t in traces]
            norms    = [round(t.spearman_norm, 4) for t in traces]
            import logging as _log
            _log.getLogger(__name__).info(
                "[WM-DEBUG b=%d] ghosts=%d seq_lens=%s rhos=%s norms=%s",
                b, len(ghost_idxs), seq_lens, rhos, norms,
            )

            all_traces[b] = traces

        # Debug override (testing only)
        if cfg.debug_force_bonus:
            for b in range(B):
                act = cfg.debug_force_action
                if act < bonus.shape[1]:
                    bonus[b, act] = cfg.debug_force_value

        return {
            'reranked_logits': base_logits + bonus,
            'wm_bonus':        bonus,
            'debug':           {},
            'rollout_traces':  all_traces,
        }
