#!/usr/bin/env python3
"""
Offline oracle dataset extraction for ETP-R1 candidate reranking research.

Pipeline (per episode timestep):
  1. Run base forward pass → get top-k ghost candidates by base logit
  2. For each candidate: actual step1 forward via preview_nav_observation
     (env auto-restores position after each preview)
  3. From each step1 position: evaluate step2 variants
     - greedy: argmax from step1 nav_logits
     - best_neighbor: oracle over all step1 ghosts; saves full pano/geometry info
  4. progress_score = step1_ndtw + α*(step2_best_ndtw - step1_ndtw)
                   = (1-α)*step1_ndtw + α*step2_best_ndtw   [α=ALPHA_S2=0.5]
     Measures improvement from step1 anchor weighted toward step2 destination.
     Falls back to step1_ndtw when step2_best is unavailable.
     Label GOOD/NEUTRAL/FAIL from (progress_score - current_ndtw)
  5. Pairwise preferences from (progress_score_i - progress_score_j) margin,
     tagged as 'strong' or 'weak'

Output: sharded pickle files + stats.json

Usage:
    cd /data/kyungjun/VLN/ETP-R1
    python scripts/preextract_oracle_dataset.py \\
        --config run_r2r/iter_train.yaml \\
        --ckpt data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth \\
        --output data/oracle_dataset/val_unseen_k6_n200 \\
        --split val_unseen \\
        --max_episodes 200 \\
        --topk 6 \\
        --step2_best
"""

import argparse
import os
import sys
import pickle
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy
from collections import defaultdict, Counter
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vlnce_baselines.config.default import get_config
from vlnce_baselines.ss_trainer_ETP_R1 import RLTrainer
from vlnce_baselines.models.graph_utils import GraphMap
from vlnce_baselines.common.utils import extract_instruction_tokens
from habitat_baselines.utils.common import batch_obs
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch

# ── Label thresholds ─────────────────────────────────────────────────────────
GOOD_THRESHOLD = 0.05    # progress_delta > threshold  → GOOD
FAIL_THRESHOLD = -0.05   # progress_delta < threshold  → FAIL
# progress_score = step1_ndtw + ALPHA_S2 * (step2_best_ndtw - step1_ndtw)
#                = (1-ALPHA_S2)*step1_ndtw + ALPHA_S2*step2_best_ndtw
ALPHA_S2 = 0.5
# Pairwise margin thresholds
PAIRWISE_STRONG_MARGIN = 0.10   # |score_i - score_j| >= this → 'strong' pair
PAIRWISE_WEAK_MARGIN   = 0.02   # margin in [weak, strong)    → 'weak' pair
# Output
SHARD_SIZE = 2000   # timestep records per pickle shard


# ---------------------------------------------------------------------------
# Extractor: subclasses RLTrainer to reuse env + policy setup
# ---------------------------------------------------------------------------

class OracleExtractor(RLTrainer):
    """Runs a read-only oracle rollout and writes candidate evaluation records."""

    def train(self):
        raise RuntimeError("Use extract() instead.")

    # ── public entry point ──────────────────────────────────────────────────
    def extract(self, args):
        self._set_config()
        self._load_gt_data()
        obs_space, act_space = self._init_envs()
        self._initialize_policy(
            self.config,
            load_from_ckpt=True,
            observation_space=obs_space,
            action_space=act_space,
        )
        self.policy.eval()
        self.waypoint_predictor.eval()
        if self.world_model is not None:
            self.world_model.eval()

        # ── Debug: confirm WM config flags ────────────────────────────────────
        cfg_wm = self.config.MODEL.WM
        print(
            f"[Oracle] WM config:"
            f" ENABLE={cfg_wm.ENABLE}"
            f" TRAIN_SCORE_HEAD={cfg_wm.TRAIN_SCORE_HEAD}"
            f" EVAL_ENABLE_RERANK={cfg_wm.EVAL_ENABLE_RERANK}"
            f" SCORE_MODE={cfg_wm.SCORE_MODE}",
            flush=True,
        )

        # ── Hard-disable all WM components (force clean base policy) ─────────
        for attr in ('wm_reranker', 'scoring_head', 'candidate_value_head'):
            obj = getattr(self, attr, None)
            if obj is not None:
                print(
                    f"[Oracle] WARNING: {attr} is not None — force-nulling"
                    f" to ensure raw base logits only",
                    flush=True,
                )
                setattr(self, attr, None)
            else:
                print(f"[Oracle] {attr} = None (clean)", flush=True)

        print(
            "[Oracle] nav_logits source: policy.net(mode='navigation') — "
            "raw base logits, no ScoringHead, no reranking",
            flush=True,
        )

        self._run_extraction(args)

    # ── main extraction loop ────────────────────────────────────────────────
    @torch.no_grad()
    def _run_extraction(self, args):
        os.makedirs(args.output, exist_ok=True)

        # Final guard: any stray WM component would contaminate nav_logits
        for attr in ('wm_reranker', 'scoring_head', 'candidate_value_head'):
            if getattr(self, attr, None) is not None:
                print(f"[Oracle] GUARD: stray {attr} detected — force-nulling", flush=True)
                setattr(self, attr, None)

        topk       = args.topk
        max_eps    = args.max_episodes
        do_s2_best = args.step2_best

        task_type     = 1   # r2r
        instr_max_len = self.config.IL.max_text_len
        instr_pad_id  = 1

        all_records = []
        stats       = defaultdict(list)
        shard_idx   = 0
        total_eps   = 0
        t0          = time.time()

        print(
            f"[Oracle] Starting extraction: max_episodes={max_eps}, "
            f"topk={topk}, step2_best={do_s2_best}, "
            f"ALPHA_S2={ALPHA_S2}, strong_margin={PAIRWISE_STRONG_MARGIN}",
            flush=True,
        )

        while total_eps < max_eps:
            # ── reset envs for a new episode batch ───────────────────────
            self.envs.resume_all()
            observations = self.envs.reset()
            observations = extract_instruction_tokens(
                observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type,
            )
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

            all_txt_ids           = batch['instruction']
            all_txt_task_encoding = batch['txt_task_encoding']
            all_txt_masks         = (all_txt_ids != instr_pad_id)
            all_txt_embeds = self.policy.net(
                mode='language',
                txt_ids=all_txt_ids,
                txt_task_encoding=all_txt_task_encoding,
                txt_masks=all_txt_masks,
            )

            self.gmaps = [
                GraphMap(False, self.config.IL.loc_noise, self.config.MODEL.merge_ghost, 0)
                for _ in range(self.envs.num_envs)
            ]
            for gmap in self.gmaps:
                gmap.collisions = []

            prev_vp        = [None]  * self.envs.num_envs
            cur_episodes   = self.envs.current_episodes()
            ep_ids         = [str(ep.episode_id) for ep in cur_episodes]
            ep_step_counts = [0]     * self.envs.num_envs
            done           = [False] * self.envs.num_envs

            for stepk in range(self.max_len):
                # ── standard forward pass ─────────────────────────────────
                wp_outputs = self.policy.net(
                    mode="waypoint",
                    waypoint_predictor=self.waypoint_predictor,
                    observations=batch,
                    in_train=False,
                )
                vp_inputs = self._vp_feature_variable(wp_outputs)
                vp_inputs.update({'mode': 'panorama'})
                pano_embeds, pano_masks = self.policy.net(**vp_inputs)
                avg_pano_embeds = (
                    torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1)
                    / torch.sum(pano_masks, 1, keepdim=True)
                )

                cur_pos, cur_ori = self.get_pos_ori()
                cur_vp_list = []
                for i in range(self.envs.num_envs):
                    if done[i]:
                        cur_vp_list.append(None)
                        continue
                    cvp, cv, cp = self.gmaps[i].identify_node(
                        cur_pos[i], cur_ori[i],
                        wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i],
                    )
                    cur_vp_list.append(cvp)
                    ce = pano_embeds[i][vp_inputs['nav_types'][i] == 1]
                    self.gmaps[i].update_graph(
                        prev_vp[i], stepk + 1,
                        cvp, cur_pos[i], avg_pano_embeds[i],
                        cv, cp, ce, None,
                    )

                nav_inputs = self._nav_gmap_variable(cur_vp_list, cur_pos, cur_ori, task_type)
                nav_inputs.update({
                    'mode': 'navigation',
                    'txt_embeds': all_txt_embeds,
                    'txt_masks': all_txt_masks,
                    'return_attentions': False,
                })
                no_vp_left = nav_inputs.pop('no_vp_left')
                nav_outs   = self.policy.net(**nav_inputs)
                nav_logits = nav_outs['global_logits']  # raw base policy logits — no SH/rerank

                # update stop scores (needed for STOP action selection)
                nav_probs = F.softmax(nav_logits, 1)
                for i in range(self.envs.num_envs):
                    if not done[i] and cur_vp_list[i] is not None:
                        self.gmaps[i].node_stop_scores[cur_vp_list[i]] = nav_probs[i, 0].data.item()

                # ── oracle extraction per env ─────────────────────────────
                for b in range(self.envs.num_envs):
                    if done[b]:
                        continue
                    ep_id    = ep_ids[b]
                    gt_path  = self.gt_data.get(ep_id, {}).get('locations', None)
                    if gt_path is None:
                        continue

                    gt_arr   = np.asarray(gt_path)
                    gt_index = int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_pos[b]), axis=1)))
                    cur_ndtw = self._stagea_current_local_ndtw(gt_path, gt_index, cur_pos[b])
                    try:
                        cur_goal_dist = float(self.envs.call_at(b, "current_dist_to_goal", {"is_train": False}))
                    except Exception:
                        cur_goal_dist = 999.0

                    vp_ids = nav_inputs['gmap_vp_ids'][b]
                    ghost_idxs = [
                        i for i, vp in enumerate(vp_ids)
                        if vp is not None and vp.startswith('g')
                    ]
                    if len(ghost_idxs) < 2:
                        continue

                    ghost_logits_b = nav_logits[b, ghost_idxs]
                    k              = min(topk, len(ghost_idxs))
                    topk_locs      = torch.topk(ghost_logits_b, k).indices.detach().cpu().tolist()
                    topk_gidxs     = [ghost_idxs[loc] for loc in topk_locs]

                    candidates = []
                    for rank, g_idx in enumerate(topk_gidxs):
                        ghost_vp = vp_ids[g_idx]
                        if ghost_vp is None or not ghost_vp.startswith('g'):
                            continue

                        base_logit  = float(nav_logits[b, g_idx].item())
                        extra_feat  = self._score_head_extra_feat(
                            nav_inputs['gmap_pos_fts'][b, g_idx],
                            nav_logits[b, g_idx],
                            ghost_logits_b,
                        )
                        logit_z     = float(extra_feat[-1].item())
                        pos_fts_7   = nav_inputs['gmap_pos_fts'][b, g_idx, :7].detach().cpu().tolist()
                        ghost_pos   = (
                            self.gmaps[b].ghost_aug_pos[ghost_vp].tolist()
                            if ghost_vp in self.gmaps[b].ghost_aug_pos
                            else list(cur_pos[b])
                        )

                        # ── step1: actual forward (env auto-restores) ─────
                        state0 = self._stagea_build_actual_preview_state(
                            b_idx=b,
                            nav_inputs=nav_inputs,
                            gmap=self.gmaps[b],
                            cur_vp=cur_vp_list[b],
                            cur_pos=cur_pos[b],
                            cur_ori=cur_ori[b],
                            task_type=task_type,
                            stepk=stepk,
                        )
                        state0['gt_index'] = gt_index

                        step1 = self._stagea_actual_forward_step(
                            b_idx=b, state=state0, action_idx=g_idx, task_type=task_type,
                        )
                        if step1 is None:
                            continue

                        step1_ndtw      = float(step1.get('local_ndtw', 0.0))
                        step1_pos       = step1['cur_pos'].tolist()
                        step1_goal_dist = float(step1.get('goal_dist', 999.0))

                        # pano feat at step1 (mean-pooled, stored as float16 to save space)
                        step1_pano_feat = (
                            step1['pano_rgb'].mean(dim=1).squeeze(0).cpu().float().numpy().astype(np.float16)
                            if step1.get('pano_rgb') is not None else None
                        )

                        step1_vp_ids       = step1['nav_inputs']['gmap_vp_ids'][0]
                        step1_nav_logits   = step1['nav_outs']['global_logits'][0]
                        step1_ghost_idxs   = [
                            i for i, vp in enumerate(step1_vp_ids)
                            if vp is not None and vp.startswith('g')
                        ]

                        # ── step2 greedy (always computed when step1 succeeded) ──
                        step2_greedy_ndtw = None
                        if len(step1_ghost_idxs) >= 1:
                            greedy_local = step1_ghost_idxs[
                                int(step1_nav_logits[step1_ghost_idxs].argmax().item())
                            ]
                            s2g = self._stagea_actual_forward_step(
                                b_idx=b,
                                state=self._build_step2_state(b, step1, gt_path, stepk + 1, task_type),
                                action_idx=greedy_local,
                                task_type=task_type,
                            )
                            if s2g is not None:
                                step2_greedy_ndtw = float(s2g.get('local_ndtw', 0.0))

                        # ── step2 oracle best (full info) ─────────────────
                        step2_best_info = None
                        if do_s2_best and len(step1_ghost_idxs) >= 1:
                            step2_best_info = self._find_best_step2(
                                b, step1, step1_ghost_idxs, step1_vp_ids,
                                gt_path, stepk + 1, task_type,
                            )

                        # ── progress_score & label ────────────────────────
                        # step1_ndtw + α*(step2_best - step1_ndtw)
                        # = (1-α)*step1 + α*step2  — interpolates between anchors
                        if step2_best_info is not None:
                            progress_score = step1_ndtw + ALPHA_S2 * (
                                step2_best_info['ndtw'] - step1_ndtw
                            )
                        else:
                            progress_score = step1_ndtw   # α=0 fallback

                        progress_delta = progress_score - cur_ndtw
                        if progress_delta > GOOD_THRESHOLD:
                            label = 'GOOD'
                        elif progress_delta < FAIL_THRESHOLD:
                            label = 'FAIL'
                        else:
                            label = 'NEUTRAL'

                        candidates.append({
                            # ── geometry / logit ──────────────────────────
                            'rank':           rank,
                            'ghost_vp':       ghost_vp,
                            'ghost_pos':      ghost_pos,
                            'base_logit':     base_logit,
                            'logit_z':        logit_z,
                            'pos_fts':        pos_fts_7,       # 7-dim from step0 perspective
                            # ── step1 ─────────────────────────────────────
                            'step1_pos':      step1_pos,
                            'step1_ndtw':     step1_ndtw,
                            'step1_goal_dist':step1_goal_dist,
                            'step1_pano_feat':step1_pano_feat, # (512,) float16
                            'delta_ndtw':     step1_ndtw - cur_ndtw,
                            # ── step2 greedy (no extra sim cost if step1 done) ──
                            'step2_greedy_ndtw': step2_greedy_ndtw,
                            # ── step2 oracle best ─────────────────────────
                            'step2_best': step2_best_info,     # dict or None (see _find_best_step2)
                            # ── composite label ───────────────────────────
                            'progress_score': progress_score,
                            'progress_delta': progress_delta,
                            'label':          label,
                        })

                    if len(candidates) < 2:
                        continue

                    # ── pairwise preferences from progress_score ──────────
                    pairwise = self._make_pairwise(candidates)

                    # ── record-level oracle stats ─────────────────────────
                    progress_scores = [c['progress_score'] for c in candidates]
                    oracle_best_prog  = max(progress_scores)
                    base_model_prog   = candidates[0]['progress_score']   # rank-0 = top-1 base

                    step1_ndtws       = [c['step1_ndtw'] for c in candidates]
                    oracle_best_s1    = max(step1_ndtws)
                    base_model_s1     = candidates[0]['step1_ndtw']

                    record = {
                        'ep_id':            ep_id,
                        'step_idx':         stepk,
                        'cur_vp':           cur_vp_list[b],
                        'cur_pos':          list(cur_pos[b]),
                        'current_ndtw':     cur_ndtw,
                        'current_goal_dist':cur_goal_dist,
                        'gt_index':         gt_index,
                        'candidates':       candidates,
                        'pairwise':         pairwise,
                        # progress-based oracle (primary)
                        'oracle_best_prog': oracle_best_prog,
                        'base_model_prog':  base_model_prog,
                        'oracle_prog_gain': oracle_best_prog - base_model_prog,
                        # step1-only oracle (kept for comparison)
                        'oracle_best_s1':   oracle_best_s1,
                        'base_model_s1':    base_model_s1,
                        'oracle_s1_gain':   oracle_best_s1 - base_model_s1,
                    }
                    all_records.append(record)
                    ep_step_counts[b] += 1

                    for c in candidates:
                        stats['label'].append(c['label'])
                    stats['oracle_prog_gain'].append(record['oracle_prog_gain'])
                    stats['oracle_s1_gain'].append(record['oracle_s1_gain'])
                    stats['base_delta'].append(base_model_s1 - cur_ndtw)
                    stats['pairwise_strong'].append(sum(1 for p in pairwise if p['strength'] == 'strong'))
                    stats['pairwise_weak'].append(sum(1 for p in pairwise if p['strength'] == 'weak'))
                    has_s2 = any(c['step2_best'] is not None for c in candidates)
                    stats['step2_best_coverage'].append(1 if has_s2 else 0)

                # ── advance main episode with properly formatted env actions ──
                cpu_a_t    = nav_logits.argmax(dim=-1).cpu().numpy()
                env_actions, next_prev_vp = self._build_env_actions(
                    cpu_a_t, nav_inputs, cur_vp_list, no_vp_left, stepk, done,
                )
                outputs  = self.envs.step(env_actions)
                obs_new, _, dones, _ = [list(x) for x in zip(*outputs)]
                obs_new = extract_instruction_tokens(
                    obs_new,
                    self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                    max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type,
                )
                batch   = batch_obs(obs_new, self.device)
                batch   = apply_obs_transforms_batch(batch, self.obs_transforms)
                prev_vp = next_prev_vp

                for i in range(self.envs.num_envs):
                    if dones[i] and not done[i]:
                        done[i]    = True
                        total_eps += 1
                        elapsed    = time.time() - t0
                        print(
                            f"[Oracle] ep {total_eps}/{max_eps} done"
                            f" | steps={ep_step_counts[i]}"
                            f" | records={len(all_records)}"
                            f" | elapsed={elapsed:.0f}s",
                            flush=True,
                        )

                if all(done) or total_eps >= max_eps:
                    break

            if len(all_records) >= SHARD_SIZE or total_eps >= max_eps:
                self._save_shard(all_records, shard_idx, args.output)
                shard_idx  += 1
                all_records = []

            if total_eps >= max_eps:
                break

        if all_records:
            self._save_shard(all_records, shard_idx, args.output)

        self._print_stats(stats, total_eps, args.output)

    # ── helpers ─────────────────────────────────────────────────────────────

    def _build_env_actions(self, cpu_a_t, nav_inputs, cur_vp_list, no_vp_left, stepk, done):
        """Convert global graph action indices to the env action dict format.

        The env expects {'action': {'act': 0|4, ...}, 'vis_info': ...}, not raw ints.
          act=0  STOP  (also: last step, no candidates left)
          act=4  GHOST (teleport to front_vp then forward to ghost_vp)

        Returns (env_actions, next_prev_vp).
        next_prev_vp[i] = front_vp for ghost actions, cur_vp for stop.
        """
        use_tryout = (
            self.config.IL.tryout
            and not self.config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING
        )
        env_actions  = []
        next_prev_vp = list(cur_vp_list)   # updated for ghost steps

        for i, gmap in enumerate(self.gmaps):
            cur_vp_i = cur_vp_list[i]

            if done[i] or cur_vp_i is None:
                # dummy action — env is already done, value doesn't matter
                env_actions.append({
                    'action': {'act': 0, 'cur_vp': cur_vp_i,
                               'stop_vp': cur_vp_i, 'stop_pos': np.zeros(3),
                               'back_path': None, 'tryout': use_tryout},
                    'vis_info': None,
                })
                continue

            action_idx  = int(cpu_a_t[i])
            vp_ids_i    = nav_inputs['gmap_vp_ids'][i]
            n_vp        = len(vp_ids_i)
            selected_vp = vp_ids_i[action_idx] if 0 <= action_idx < n_vp else None
            vp_type     = ('stop'    if action_idx == 0 else
                           'ghost'   if (selected_vp and selected_vp.startswith('g')) else
                           'visited')
            is_stop     = (action_idx == 0
                           or stepk == self.max_len - 1
                           or bool(no_vp_left[i])
                           or vp_type != 'ghost'
                           or selected_vp not in gmap.ghost_aug_pos)

            print(
                f"[env_action] i={i} step={stepk}"
                f" global_idx={action_idx}/{n_vp}"
                f" vp={selected_vp} type={vp_type}"
                f" no_vp_left={bool(no_vp_left[i])}"
                f" is_stop={is_stop}",
                flush=True,
            )

            if is_stop:
                vp_scores = list(gmap.node_stop_scores.items())
                if vp_scores:
                    stop_vp  = vp_scores[int(np.argmax([s for _, s in vp_scores]))][0]
                    stop_pos = gmap.node_pos[stop_vp]
                else:
                    stop_vp  = cur_vp_i
                    stop_pos = gmap.node_pos.get(cur_vp_i, np.zeros(3))
                back_path = None
                if self.config.IL.back_algo == 'control':
                    sp = gmap.shortest_path.get(cur_vp_i, {}).get(stop_vp, [])
                    back_path = [(vp, gmap.node_pos[vp]) for vp in sp][1:]
                env_actions.append({
                    'action': {'act': 0, 'cur_vp': cur_vp_i,
                               'stop_vp': stop_vp, 'stop_pos': stop_pos,
                               'back_path': back_path, 'tryout': use_tryout},
                    'vis_info': None,
                })
            else:
                ghost_vp  = selected_vp
                ghost_pos = gmap.ghost_aug_pos[ghost_vp]
                _, front_vp = gmap.front_to_ghost_dist(ghost_vp)
                front_pos   = gmap.node_pos[front_vp]
                back_path   = None
                if self.config.IL.back_algo == 'control':
                    sp = gmap.shortest_path.get(cur_vp_i, {}).get(front_vp, [])
                    back_path = [(vp, gmap.node_pos[vp]) for vp in sp][1:]
                env_actions.append({
                    'action': {'act': 4, 'cur_vp': cur_vp_i,
                               'front_vp': front_vp, 'front_pos': front_pos,
                               'ghost_vp': ghost_vp, 'ghost_pos': ghost_pos,
                               'back_path': back_path, 'tryout': use_tryout},
                    'vis_info': None,
                })
                next_prev_vp[i] = front_vp   # graph advances from front_vp next step
                if self.config.MODEL.consume_ghost:
                    gmap.delete_ghost(ghost_vp)

        return env_actions, next_prev_vp

    def _find_best_step2(self, b_idx, step1_state, step1_ghost_idxs,
                         step1_vp_ids, gt_path, stepk, task_type):
        """Iterate all step1 ghosts; return full info dict for the best one."""
        best_ndtw = -1.0
        best_info = None

        step1_pos_fts = step1_state['nav_inputs']['gmap_pos_fts']  # (1, max_L, 7)

        for s2_gidx in step1_ghost_idxs:
            s2_state = self._build_step2_state(b_idx, step1_state, gt_path, stepk, task_type)
            step2    = self._stagea_actual_forward_step(
                b_idx=b_idx, state=s2_state, action_idx=s2_gidx, task_type=task_type,
            )
            if step2 is None:
                continue
            n = float(step2.get('local_ndtw', 0.0))
            if n > best_ndtw:
                best_ndtw = n
                # ── save full info for this best step2 candidate ──────
                pano_rgb = step2.get('pano_rgb')
                pano_feat = (
                    pano_rgb.mean(dim=1).squeeze(0).cpu().float().numpy().astype(np.float16)
                    if pano_rgb is not None else None
                )
                # pos_fts of the chosen step2 ghost from step1's perspective
                s2_pos_fts = (
                    step1_pos_fts[0, s2_gidx, :7].detach().cpu().tolist()
                    if s2_gidx < step1_pos_fts.shape[1] else None
                )
                best_info = {
                    'ndtw':      n,
                    'goal_dist': float(step2.get('goal_dist', 999.0)),
                    'pos':       step2['cur_pos'].tolist(),
                    'pano_feat': pano_feat,    # (512,) float16 — mean-pooled 12-view pano
                    'ghost_vp':  step1_vp_ids[s2_gidx],
                    'pos_fts':   s2_pos_fts,   # 7-dim from step1 perspective
                }

        return best_info  # None if no step2 found

    def _build_step2_state(self, b_idx, step1_state, gt_path, stepk, task_type):
        """Build an isolated state dict rooted at step1's position for step2 forward."""
        state = self._stagea_build_actual_preview_state(
            b_idx=b_idx,
            nav_inputs=step1_state['nav_inputs'],
            gmap=step1_state['gmap'],
            cur_vp=step1_state['cur_vp'],
            cur_pos=step1_state['cur_pos'],
            cur_ori=step1_state['cur_ori'],
            task_type=task_type,
            stepk=stepk,
        )
        # recompute gt_index from step1's position (state already has gt_path from self.gt_data,
        # but gt_index was computed from step0; override to match step1's position)
        gt_arr = np.asarray(gt_path)
        step1_arr = np.asarray(step1_state['cur_pos'])
        state['gt_index'] = int(np.argmin(np.linalg.norm(gt_arr - step1_arr, axis=1)))
        return state

    @staticmethod
    def _make_pairwise(candidates):
        """Pairwise preferences by progress_score; tagged as strong / weak."""
        pairs = []
        for i, j in combinations(range(len(candidates)), 2):
            si = candidates[i]['progress_score']
            sj = candidates[j]['progress_score']
            margin = abs(si - sj)
            if margin >= PAIRWISE_STRONG_MARGIN:
                pairs.append({'i': i, 'j': j, 'i_better': bool(si > sj), 'strength': 'strong'})
            elif margin >= PAIRWISE_WEAK_MARGIN:
                pairs.append({'i': i, 'j': j, 'i_better': bool(si > sj), 'strength': 'weak'})
        return pairs

    def _save_shard(self, records, shard_idx, output_dir):
        path = os.path.join(output_dir, f"shard_{shard_idx:04d}.pkl")
        with open(path, 'wb') as f:
            pickle.dump(records, f, protocol=4)
        print(f"[Oracle] Saved shard {shard_idx}: {len(records)} records → {path}", flush=True)

    def _print_stats(self, stats, total_eps, output_dir):
        label_counts = Counter(stats['label'])
        total_cands  = sum(label_counts.values())

        prog_gains  = np.array(stats['oracle_prog_gain']) if stats['oracle_prog_gain'] else np.zeros(1)
        s1_gains    = np.array(stats['oracle_s1_gain'])   if stats['oracle_s1_gain']   else np.zeros(1)
        base_deltas = np.array(stats['base_delta'])        if stats['base_delta']        else np.zeros(1)
        s2_cov      = np.array(stats['step2_best_coverage']) if stats['step2_best_coverage'] else np.zeros(1)
        n_strong    = int(sum(stats['pairwise_strong']))
        n_weak      = int(sum(stats['pairwise_weak']))

        print("\n" + "=" * 64)
        print("ORACLE DATASET SANITY STATS")
        print("=" * 64)
        print(f"Episodes processed   : {total_eps}")
        print(f"Timesteps (records)  : {len(stats['oracle_prog_gain'])}")
        print(f"Candidate evals      : {total_cands}")
        print(f"step2_best coverage  : {s2_cov.mean():.1%}  (timesteps with ≥1 step2_best)")
        print(f"\nLabel distribution  (progress_score = step1 + {ALPHA_S2}×step2_best):")
        for lbl in ['GOOD', 'NEUTRAL', 'FAIL']:
            n   = label_counts.get(lbl, 0)
            pct = 100.0 * n / max(total_cands, 1)
            print(f"  {lbl:7s}: {n:6d}  ({pct:.1f}%)")
        print(f"\nOracle progress gain  (oracle_best_prog - base_model_prog):")
        print(f"  mean={prog_gains.mean():.4f}  median={np.median(prog_gains):.4f}"
              f"  >0: {(prog_gains > 0).mean():.1%}  >0.05: {(prog_gains > 0.05).mean():.1%}")
        print(f"\nOracle step1 gain     (oracle_best_s1 - base_model_s1):")
        print(f"  mean={s1_gains.mean():.4f}  median={np.median(s1_gains):.4f}"
              f"  >0: {(s1_gains > 0).mean():.1%}  >0.05: {(s1_gains > 0.05).mean():.1%}")
        print(f"\nBase model delta_ndtw at step1:")
        print(f"  mean={base_deltas.mean():.4f}  >0: {(base_deltas > 0).mean():.1%}")
        print(f"\nPairwise pairs:  strong={n_strong}  weak={n_weak}  total={n_strong+n_weak}")
        print("=" * 64)

        stats_dict = {
            'total_episodes':          total_eps,
            'total_candidate_evals':   total_cands,
            'step2_best_coverage':     float(s2_cov.mean()),
            'label_counts':            dict(label_counts),
            'label_thresholds':        {'ALPHA_S2': ALPHA_S2, 'good': GOOD_THRESHOLD, 'fail': FAIL_THRESHOLD},
            'oracle_prog_gain_mean':   float(prog_gains.mean()),
            'oracle_prog_gain_median': float(np.median(prog_gains)),
            'oracle_prog_gain_gt0':    float((prog_gains > 0).mean()),
            'oracle_prog_gain_gt005':  float((prog_gains > 0.05).mean()),
            'oracle_s1_gain_mean':     float(s1_gains.mean()),
            'oracle_s1_gain_gt0':      float((s1_gains > 0).mean()),
            'base_delta_mean':         float(base_deltas.mean()),
            'base_delta_gt0':          float((base_deltas > 0).mean()),
            'pairwise_strong_count':   n_strong,
            'pairwise_weak_count':     n_weak,
        }
        stats_path = os.path.join(output_dir, 'stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats_dict, f, indent=2)
        print(f"\nStats → {stats_path}")
        print("=" * 64)


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def build_config(args):
    opts = [
        'EVAL.SPLIT', args.split,
        'IL.load_from_ckpt', 'True',
        'IL.ckpt_to_load', args.ckpt,
        'IL.is_requeue', 'False',
        'GPU_NUMBERS', '1',
        'NUM_ENVIRONMENTS', str(args.num_envs),
        'SIMULATOR_GPU_IDS', f'[{args.gpu}]',
        'TORCH_GPU_IDS', f'[{args.gpu}]',
        'MODEL.WM.ENABLE', 'False',
        'MODEL.WM.TRAIN_WM', 'False',
        'MODEL.WM.TRAIN_SCORE_HEAD', 'False',
        'MODEL.WM.TRAIN_CVH', 'False',
        'MODEL.WM.EVAL_ENABLE_RERANK', 'False',
        'MODEL.WM.SCORE_MODE', 'none',   # prevents ScoringHead init (default 'sh_score' would init it)
    ]
    if args.pretrained_path:
        opts += ['MODEL.pretrained_path', args.pretrained_path]
    if args.episode_count > 0:
        opts += ['EVAL.EPISODE_COUNT', str(args.episode_count)]

    cfg = get_config(args.config, opts)
    cfg.defrost()
    cfg.local_rank = 0
    cfg.TASK_CONFIG.DATASET.SPLIT = args.split
    cfg.freeze()
    return cfg


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Offline oracle dataset extraction")
    p.add_argument('--config', default='run_r2r/iter_train.yaml')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--pretrained_path', default='',
                   help='Override MODEL.pretrained_path in config')
    p.add_argument('--output', required=True)
    p.add_argument('--split', default='val_unseen')
    p.add_argument('--max_episodes', type=int, default=200)
    p.add_argument('--episode_count', type=int, default=-1)
    p.add_argument('--topk', type=int, default=6)
    p.add_argument('--step2_best', action='store_true',
                   help='Compute oracle step2 (all step1 ghosts); required for full labels')
    p.add_argument('--num_envs', type=int, default=1)
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    os.chdir(ROOT)

    cfg = build_config(args)
    extractor = OracleExtractor(cfg)
    extractor.extract(args)
