"""
ScoringHead-guided reranker (sh_score mode only).

Final_Logit = Base_Logit + lambda_fusion * zscore(pred_ndtw) * etp_std
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch


@dataclass
class ScoringRerankerConfig:
    root_topk: int = 8
    rerank_topk: int = 4
    horizon: int = 2
    lambda_fusion: float = 0.25
    score_mode: str = "sh_score"
    lambda_ndtw: float = 3.0   # bonus scale for oracle_ndtw mode


class ScoringReranker:
    def __init__(self, cfg: ScoringRerankerConfig):
        self.cfg = cfg

    @staticmethod
    def _score_head_extra_feats(
        pos_fts: torch.Tensor,
        ghost_logits: Optional[torch.Tensor] = None,
        ref_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return pos_fts.detach().float()

    def _normalize_scores(self, scores: List[float]) -> np.ndarray:
        """Robust z-score, scaled by lambda_fusion."""
        s = np.array(scores, dtype=np.float32)
        if s.size <= 1:
            return np.zeros_like(s, dtype=np.float32)
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med)))
        if mad < 1e-6:
            return np.zeros_like(s, dtype=np.float32)
        z = (s - med) / (1.4826 * mad + 1e-6)
        return self.cfg.lambda_fusion * z

    def rerank(
        self,
        nav_outs: Dict[str, torch.Tensor],
        txt_masks: torch.Tensor,
        trainer: Any,
        nav_inputs: Dict,
        gmaps: List,
        cur_vp: List[str],
        cur_pos: List,
        cur_ori: List,
        task_type: Any,
        stepk: int,
        scoring_head: Any = None,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        B = len(nav_inputs['gmap_vp_ids'])
        base_logits = nav_outs['global_logits']
        bonus = torch.zeros_like(base_logits)

        if cfg.score_mode == 'oracle_ndtw':
            return self._rerank_oracle_ndtw(
                B, base_logits, bonus, nav_inputs, gmaps,
                cur_vp, cur_pos, cur_ori, task_type, stepk, trainer,
            )

        if cfg.score_mode != 'sh_score' or scoring_head is None:
            return {'reranked_logits': base_logits, 'scoring_bonus': bonus, 'debug': {}}

        for b in range(B):
            vp_ids = nav_inputs['gmap_vp_ids'][b]
            ghost_idxs = [
                i for i, vp in enumerate(vp_ids)
                if vp is not None and vp.startswith('g')
            ]
            if not ghost_idxs:
                continue

            gmap_embeds = nav_outs.get('gmap_embeds')
            if gmap_embeds is None:
                continue

            g_logits = base_logits[b, ghost_idxs]
            k = min(cfg.rerank_topk, len(ghost_idxs))
            if k <= 1:
                continue

            topk_loc = torch.topk(g_logits, k).indices.cpu().tolist()
            topk_gidx = [ghost_idxs[i] for i in topk_loc]
            ghost_etps = gmap_embeds[b, topk_gidx]                    # (k, 768)
            n_g = len(topk_gidx)

            pos_fts = nav_inputs['gmap_pos_fts'][b, topk_gidx]
            topk_logits = base_logits[b, topk_gidx]
            extra_feats = self._score_head_extra_feats(
                pos_fts, topk_logits, ref_logits=g_logits
            )

            txt_rep   = nav_inputs['txt_embeds'][b:b+1].expand(n_g, -1, -1)
            tmask_rep = txt_masks[b:b+1].expand(n_g, -1)

            with torch.no_grad():
                all_scores = scoring_head(
                    txt_rep, tmask_rep,
                    ghost_etp=ghost_etps,
                    extra_feats=extra_feats,
                )                                                      # (n_g,)

            etp_std = float(g_logits.float().std().clamp(min=1e-4))
            b_arr = self._normalize_scores(all_scores.float().cpu().tolist())  # zscore only
            for i, g_idx in enumerate(topk_gidx):
                bonus[b, g_idx] = float(b_arr[i]) * etp_std

        return {
            'reranked_logits': base_logits + bonus,
            'scoring_bonus': bonus,
            'debug': {},
        }

    def diagnose_sh(
        self,
        nav_outs: Dict[str, torch.Tensor],
        txt_masks: torch.Tensor,
        trainer: Any,
        nav_inputs: Dict,
        gmaps: List,
        cur_pos: List,
        scoring_head: Any,
    ) -> Dict[str, List[float]]:
        """Compute SH quality metrics vs oracle without modifying logits.

        Returns per-step lists for:
          spearman_pred_oracle  : Spearman(pred_score, oracle_delta) over top-k ghosts
          top1_match_rate       : pred top-1 == oracle top-1
          pred_top1_delta_gain  : oracle_delta[pred_top1] - oracle_delta[base_top1]
          pred_top1_oracle_delta: oracle_delta of pred top-1 ghost
          base_top1_oracle_delta: oracle_delta of base logit top-1 ghost
          spearman_pred_base    : Spearman(pred_score, base_logit) over top-k
        """
        from scipy.stats import spearmanr

        cfg = self.cfg
        B = len(nav_inputs['gmap_vp_ids'])
        base_logits = nav_outs['global_logits']
        gmap_embeds = nav_outs.get('gmap_embeds')
        diag: Dict[str, List[float]] = {
            'spearman_pred_oracle': [],
            'top1_match_rate': [],
            'pred_top1_delta_gain': [],
            'pred_top1_oracle_delta': [],
            'base_top1_oracle_delta': [],
            'spearman_pred_base': [],
        }

        for b in range(B):
            vp_ids = nav_inputs['gmap_vp_ids'][b]
            gmap = gmaps[b]
            ghost_idxs = [
                i for i, vp in enumerate(vp_ids)
                if vp is not None and vp.startswith('g') and vp in gmap.ghost_aug_pos
            ]
            if len(ghost_idxs) < 2 or gmap_embeds is None:
                continue

            g_logits = base_logits[b, ghost_idxs]
            k = min(cfg.rerank_topk, len(ghost_idxs))
            if k < 2:
                continue

            topk_loc = torch.topk(g_logits, k).indices.cpu().tolist()
            topk_gidx = [ghost_idxs[i] for i in topk_loc]

            ghost_etps = gmap_embeds[b, topk_gidx]
            n_g = len(topk_gidx)
            pos_fts = nav_inputs['gmap_pos_fts'][b, topk_gidx]
            topk_logits = base_logits[b, topk_gidx]
            extra_feats = self._score_head_extra_feats(pos_fts, topk_logits, ref_logits=g_logits)
            txt_rep = nav_inputs['txt_embeds'][b:b+1].expand(n_g, -1, -1)
            tmask_rep = txt_masks[b:b+1].expand(n_g, -1)

            with torch.no_grad():
                pred_scores = scoring_head(
                    txt_rep, tmask_rep, ghost_etp=ghost_etps, extra_feats=extra_feats,
                ).float().cpu().numpy()

            ep_id = str(trainer.envs.current_episodes()[b].episode_id)
            gt_path = trainer.gt_data.get(ep_id, {}).get('locations', None)
            if gt_path is None:
                continue

            gt_arr = np.asarray(gt_path)
            cur_p = list(cur_pos[b]) if hasattr(cur_pos[b], '__iter__') else cur_pos[b]
            gt_index = int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_p), axis=1)))
            baseline = trainer._scoring_compute_local_ndtw(gt_path, gt_index, [cur_p, cur_p])

            oracle_deltas = np.array([
                trainer._scoring_compute_local_ndtw(
                    gt_path, gt_index,
                    [cur_p, gmap.ghost_aug_pos[vp_ids[g_idx]].tolist()]
                ) - baseline
                for g_idx in topk_gidx
            ], dtype=np.float32)

            base_logits_arr = topk_logits.float().cpu().numpy()

            pred_top1 = int(np.argmax(pred_scores))
            oracle_top1 = int(np.argmax(oracle_deltas))

            diag['top1_match_rate'].append(float(pred_top1 == oracle_top1))
            diag['pred_top1_delta_gain'].append(
                float(oracle_deltas[pred_top1]) - float(oracle_deltas[0])  # vs base top-1
            )
            diag['pred_top1_oracle_delta'].append(float(oracle_deltas[pred_top1]))
            diag['base_top1_oracle_delta'].append(float(oracle_deltas[0]))

            corr_po = float(spearmanr(pred_scores, oracle_deltas).correlation)
            if np.isfinite(corr_po):
                diag['spearman_pred_oracle'].append(corr_po)

            corr_pb = float(spearmanr(pred_scores, base_logits_arr).correlation)
            if np.isfinite(corr_pb):
                diag['spearman_pred_base'].append(corr_pb)

        return diag

    def _rerank_oracle_ndtw(
        self, B, base_logits, bonus, nav_inputs, gmaps,
        cur_vp, cur_pos, cur_ori, task_type, stepk, trainer,
    ):
        """Oracle upper-bound: gt-path nDTW reranking.

        horizon=1: score[g] = nDTW([cur_pos, ghost_aug_pos[g]])            — coordinate only, 0 previews
        horizon=2: score[g] = nDTW([cur_pos, ghost_aug_pos[g], g2_pos])    — step1 real preview, step2 coord
                   where g2 = argmax ghost (by logit) from step1 nav graph
        Requires gt_data to be loaded (call _load_gt_data before rollout).
        """
        cfg = self.cfg
        debug_info = {}

        for b in range(B):
            vp_ids = nav_inputs['gmap_vp_ids'][b]
            gmap   = gmaps[b]
            ghost_idxs = [
                i for i, vp in enumerate(vp_ids)
                if vp is not None and vp.startswith('g') and vp in gmap.ghost_aug_pos
            ]
            if not ghost_idxs:
                continue

            g_logits = base_logits[b, ghost_idxs]
            k = min(cfg.rerank_topk, len(ghost_idxs))
            if k < 1:
                continue

            topk_loc  = torch.topk(g_logits, k).indices.cpu().tolist()
            topk_gidx = [ghost_idxs[i] for i in topk_loc]

            # Look up gt_path for this episode (no gmap clone needed)
            cur_episodes = trainer.envs.current_episodes()
            ep_id   = str(cur_episodes[b].episode_id)
            gt_path = trainer.gt_data.get(ep_id, {}).get('locations', None) if hasattr(trainer, 'gt_data') else None
            gt_arr  = np.asarray(gt_path) if gt_path is not None else None
            gt_index = (
                int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_pos[b]), axis=1)))
                if gt_arr is not None else 0
            )

            cur_p = list(cur_pos[b]) if hasattr(cur_pos[b], '__iter__') else cur_pos[b]

            # baseline: nDTW of staying at current position (no movement)
            baseline_ndtw = trainer._scoring_compute_local_ndtw(gt_path, gt_index, [cur_p, cur_p])

            scores = []
            for g_idx in topk_gidx:
                ghost_vp  = vp_ids[g_idx]
                ghost_pos = gmap.ghost_aug_pos[ghost_vp].tolist()

                if cfg.horizon >= 2:
                    # Clone gmap fresh per candidate — _scoring_actual_forward_step mutates gmap in-place
                    state_copy = trainer._scoring_build_actual_preview_state(
                        b_idx=b, nav_inputs=nav_inputs, gmap=gmap,
                        cur_vp=cur_vp[b], cur_pos=cur_pos[b], cur_ori=cur_ori[b],
                        task_type=task_type, stepk=stepk,
                    )
                    state_copy['gt_path']  = gt_path
                    state_copy['gt_index'] = gt_index
                    step1 = trainer._scoring_actual_forward_step(
                        b_idx=b, state=state_copy, action_idx=g_idx, task_type=task_type,
                    )
                    if step1 is None:
                        scores.append(trainer._scoring_compute_local_ndtw(gt_path, gt_index, [cur_p, ghost_pos]) - baseline_ndtw)
                        continue

                    # step2: use step1 nav graph ghost coords, pick argmax by logit
                    s1_gmap    = step1.get('gmap')
                    s1_nav     = step1.get('nav_inputs')
                    s1_outs    = step1.get('nav_outs')
                    s1_pos     = step1.get('cur_pos')
                    s1_gt_idx  = step1.get('gt_index', gt_index)
                    s1_p       = s1_pos.tolist() if hasattr(s1_pos, 'tolist') else list(s1_pos)

                    path = [cur_p, ghost_pos]
                    if s1_gmap is not None and s1_nav is not None and s1_outs is not None:
                        s1_vp_ids     = s1_nav['gmap_vp_ids'][0]
                        s1_logits     = s1_outs['global_logits'][0]
                        s1_ghost_idxs = [
                            i for i, vp in enumerate(s1_vp_ids)
                            if vp is not None and vp.startswith('g') and vp in s1_gmap.ghost_aug_pos
                        ]
                        if s1_ghost_idxs:
                            best_s2_local = int(s1_logits[s1_ghost_idxs].argmax().item())
                            g2_vp  = s1_vp_ids[s1_ghost_idxs[best_s2_local]]
                            g2_pos = s1_gmap.ghost_aug_pos[g2_vp].tolist()
                            path   = [cur_p, ghost_pos, g2_pos]

                    score = trainer._scoring_compute_local_ndtw(gt_path, s1_gt_idx, path) - baseline_ndtw
                else:
                    # horizon=1: coordinate only, no preview
                    path  = [cur_p, ghost_pos]
                    score = trainer._scoring_compute_local_ndtw(gt_path, gt_index, path) - baseline_ndtw

                scores.append(score)

            s = np.array(scores, dtype=np.float32)
            med = float(np.median(s))
            mad = float(np.median(np.abs(s - med)))
            z = (s - med) / (1.4826 * mad + 1e-6) if mad >= 1e-6 else np.zeros_like(s)
            etp_std = float(g_logits.float().std().clamp(min=1e-4))
            for i, g_idx in enumerate(topk_gidx):
                bonus[b, g_idx] = float(cfg.lambda_fusion * etp_std * z[i])

            debug_info[b] = {
                'gt_index': gt_index,
                'scores':   [round(s, 4) for s in scores],
            }

        return {
            'reranked_logits': base_logits + bonus,
            'scoring_bonus': bonus,
            'debug': debug_info,
        }
