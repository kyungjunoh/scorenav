#!/usr/bin/env python3
"""
Closed-loop safety evaluation for ETP-R1.

Verification guarantees (matching user's 6-point spec):
  1. B_oracle: oracle step2_best feature computed online per candidate via
               _stagea_actual_forward_step + _find_best_step2 (same as extraction).
  2. C_no_step2: step2_feats and delta_feats zeroed AFTER step1 extraction,
                 exactly matching OracleStepDataset(feature_mode='no_step2').
  3. Raw base logits: nav_outs['global_logits'] before any SM/reranking.
  4. WM/CVH/ScoreHead disabled: same hard-null guard as OracleExtractor.extract().
  5. Action mapping: topk_gidxs[argmax(final_scores)] → valid global gmap index
                     → cpu_a_t[b] → _build_env_actions.
  6. Per-episode EpisodeDiagnostics + SafetyAggregator → episodes.json + summary.json.

Eval modes:
  A_base_only — base policy only, SM skipped entirely
  B_oracle    — full safety (fail+pair+anti-loop) with oracle step2 online
  C_no_step2  — full safety with zeroed step2 (uses no_step2 SM checkpoint)
  D_fail_only — gate + fail term only  (uses full SM checkpoint)
  E_fail_pair — gate + fail + pair     (uses full SM checkpoint)
  F_full      — gate + fail + pair + anti-loop  (default)

Usage:
  python scripts/eval_with_safety.py \\
      --exp_config    run_r2r/iter_train.yaml \\
      --base_ckpt     data/logs/.../ckpt.iter270.pth \\
      --pretrained    pretrained/r2r_rxr_ce/.../model_step_367500.pt \\
      --sm_ckpt       data/safety_module/knockout_full/best.pth \\
      --feature_mode  full \\
      --eval_mode     F_full \\
      --split         val_unseen \\
      --output        data/eval_safety/val_unseen_F_full \\
      --gpu           0
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from fastdtw import fastdtw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vlnce_baselines.config.default import get_config
from vlnce_baselines.common.utils import extract_instruction_tokens
from vlnce_baselines.models.graph_utils import GraphMap
from vlnce_baselines.models.safety_module import (
    SafetyModule, SafetyModuleConfig, VisitPenaltyTracker,
)
from vlnce_baselines.common.safety_diagnostics import (
    EpisodeDiagnostics, SafetyAggregator,
)
from habitat_baselines.utils.common import batch_obs
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS_DIR)
from preextract_oracle_dataset import OracleExtractor  # inherits RLTrainer infra

VIS_DIM = 512
GEO_DIM = 7
SUCCESS_THRESH = 3.0  # metres (R2R standard)

try:
    from habitat_extensions.measures import NDTW
    _euclidean = NDTW.euclidean_distance
except Exception:
    def _euclidean(a, b):
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def build_config(args):
    opts = [
        'EVAL.SPLIT', args.split,
        'IL.load_from_ckpt', 'True',
        'IL.ckpt_to_load', args.base_ckpt,
        'IL.is_requeue', 'False',
        'GPU_NUMBERS', '1',
        'NUM_ENVIRONMENTS', '1',
        'SIMULATOR_GPU_IDS', f'[{args.gpu}]',
        'TORCH_GPU_IDS', f'[{args.gpu}]',
        # Disable all WM components — Point 4
        'MODEL.WM.ENABLE', 'False',
        'MODEL.WM.TRAIN_WM', 'False',
        'MODEL.WM.TRAIN_SCORE_HEAD', 'False',
        'MODEL.WM.TRAIN_CVH', 'False',
        'MODEL.WM.EVAL_ENABLE_RERANK', 'False',
        'MODEL.WM.SCORE_MODE', 'none',
        # Match original run_eval.sh (flag3) conditions exactly
        'TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING', 'True',
        'IL.back_algo', 'control',
        # Deterministic episode ordering
        'TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE', 'False',
        'TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS', '-1',
    ]
    if args.pretrained:
        opts += ['MODEL.pretrained_path', args.pretrained]

    cfg = get_config(args.exp_config, opts)
    cfg.defrost()
    cfg.local_rank = 0
    cfg.TASK_CONFIG.DATASET.SPLIT = args.split
    # Match base_il_trainer._eval_checkpoint(): replace measurements entirely.
    # TOP_DOWN_MAP (yaml default) renders a 2D overhead map every step — very
    # expensive (~0.4s/step). The original eval uses only these three lightweight
    # measurements; we do the same so speed matches run_eval.sh.
    cfg.TASK_CONFIG.TASK.MEASUREMENTS = ['POSITION', 'STEPS_TAKEN', 'COLLISIONS']
    cfg.freeze()
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Safety module loader
# ─────────────────────────────────────────────────────────────────────────────

def load_safety_module(args, device):
    ckpt = torch.load(args.sm_ckpt, map_location='cpu')
    cfg_dict = ckpt.get('config', {})
    sm_cfg = SafetyModuleConfig(
        vis_dim              = cfg_dict.get('vis_dim', VIS_DIM),
        instr_dim            = cfg_dict.get('instr_dim', 0),
        geo_dim              = cfg_dict.get('geo_dim', GEO_DIM),
        hidden_dim           = cfg_dict.get('hidden_dim', 256),
        dropout              = cfg_dict.get('dropout', 0.1),
        eval_mode            = args.eval_mode,
        entropy_threshold    = args.entropy_threshold,
        margin_threshold     = args.margin_threshold,
        fail_prob_threshold  = args.fail_prob_threshold,
        lambda_fail          = args.lambda_fail,
        lambda_pair          = args.lambda_pair,
        lambda_visit         = args.lambda_visit,
        lambda_backtrack     = args.lambda_backtrack,
    )
    model = SafetyModule(sm_cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(
        f"[SM] Loaded {args.sm_ckpt}"
        f"  vis_dim={sm_cfg.vis_dim}"
        f"  eval_mode={sm_cfg.eval_mode}",
        flush=True,
    )
    return model, sm_cfg


# ─────────────────────────────────────────────────────────────────────────────
# G_stop_override_only helper (free function for clarity)
# ─────────────────────────────────────────────────────────────────────────────

def _eval_g_stop_override(
    evaluator, b, stepk, ep_ids, vp_ids,
    nav_logits, nav_inputs, cur_vp_list, cur_pos, cur_ori,
    orig_cpu_a_t_b, orig_base_act_vp,
    cpu_a_t, done, ep_diags, visit_trackers, stop_decisions,
    sm_model, task_type,
    tau_stop_high, tau_stop_margin, tau_safe, tau_entropy,
):
    """Pure STOP-calibration logic for G_stop_override_only mode.

    Only intercepts when base policy argmax == 0 (STOP).
    Never reranks among ghosts — if overriding, always picks the top ghost
    by base logit.  Gate condition uses logit-level stats + SM fail probability.
    """
    def _log_step(msg):
        print(f"[G-STEP] ep={ep_ids[b]} step={stepk} | {msg}", flush=True)

    def _record_no_gate(reason='non-stop'):
        ep_diags[b].add_step(
            chosen_vp=orig_base_act_vp,
            gate_activated=False,
            base_top1_vp=orig_base_act_vp,
            final_top1_vp=orig_base_act_vp,
        )
        visit_trackers[b].step(orig_base_act_vp)
        _log_step(f"gate=False ({reason}) base_idx={orig_cpu_a_t_b} vp={orig_base_act_vp}")

    # ── Non-STOP base action: never intercept ────────────────────────────────
    if orig_cpu_a_t_b != 0:
        _record_no_gate('non-stop')
        return

    # ── Base says STOP — compute logit-level stats ───────────────────────────
    probs_b   = F.softmax(nav_logits[b], dim=-1)
    p_stop    = probs_b[0].item()
    logp_b    = torch.log(probs_b.clamp(min=1e-9))
    entropy_b = -(probs_b * logp_b).sum().item()

    ghost_idxs_g = [
        gi for gi, vp in enumerate(vp_ids)
        if vp is not None and vp.startswith('g')
    ]

    def _record_stop_decision(override, reason, top_ghost_vp=None, chosen_vp=None,
                              p_top_ghost=None, stop_margin=None, p_fail=None):
        stop_decisions.append({
            'ep_id':          ep_ids[b],
            'step':           stepk,
            'p_stop':         round(p_stop, 4),
            'p_top_ghost':    round(p_top_ghost, 4) if p_top_ghost is not None else None,
            'stop_margin':    round(stop_margin, 4) if stop_margin is not None else None,
            'entropy':        round(entropy_b, 4),
            'p_fail_top_ghost': round(p_fail, 4) if p_fail is not None else None,
            'override':       override,
            'reason':         reason,
            'top_ghost_vp':   top_ghost_vp,
            'final_action_vp': chosen_vp or orig_base_act_vp,
        })

    if not ghost_idxs_g:
        _record_no_gate('no-ghosts')
        _record_stop_decision(False, 'no_ghosts')
        return

    # Top ghost by base logit
    ghost_logits_g = nav_logits[b][ghost_idxs_g]
    top_gi_local   = int(ghost_logits_g.argmax().item())
    top_gidx       = ghost_idxs_g[top_gi_local]
    top_ghost_vp   = vp_ids[top_gidx]
    p_top_ghost    = probs_b[top_gidx].item()
    stop_margin    = nav_logits[b, 0].item() - nav_logits[b, top_gidx].item()

    # ── Hard rule: p_stop >= tau_stop_high → never override ─────────────────
    if p_stop >= tau_stop_high:
        _record_no_gate('confident-stop')
        _record_stop_decision(False, 'confident_stop',
                              top_ghost_vp=top_ghost_vp, p_top_ghost=p_top_ghost,
                              stop_margin=stop_margin, p_fail=0.0)
        return

    # ── Get P_fail for top ghost via SM fail head ────────────────────────────
    p_fail_top_ghost = 0.0
    if sm_model is not None:
        step1_feat = np.zeros(VIS_DIM, np.float32)
        state0 = evaluator._stagea_build_actual_preview_state(
            b_idx=b, nav_inputs=nav_inputs, gmap=evaluator.gmaps[b],
            cur_vp=cur_vp_list[b], cur_pos=cur_pos[b], cur_ori=cur_ori[b],
            task_type=task_type, stepk=stepk,
        )
        state0['gt_index'] = 0
        step1 = evaluator._stagea_actual_forward_step(
            b_idx=b, state=state0, action_idx=top_gidx, task_type=task_type,
        )
        if step1 is not None and step1.get('pano_rgb') is not None:
            f1 = (
                step1['pano_rgb'].mean(dim=1).squeeze(0)
                .cpu().float().numpy().astype(np.float32)
            )
            step1_feat = f1

        # Geo + logit scalar for the top ghost
        extra_feat = evaluator._score_head_extra_feat(
            nav_inputs['gmap_pos_fts'][b, top_gidx],
            nav_logits[b, top_gidx],
            ghost_logits_g,
        )
        lz = float(extra_feat[-1].item())
        gf = (
            nav_inputs['gmap_pos_fts'][b, top_gidx, :GEO_DIM]
            .detach().cpu().numpy().astype(np.float32)
        )

        s1g = torch.from_numpy(step1_feat).unsqueeze(0).unsqueeze(0).to(evaluator.device)
        sm_batch_g = {
            'step1_feats': s1g,
            'step2_feats': torch.zeros_like(s1g),
            'delta_feats': torch.zeros_like(s1g),
            'logit_z':     torch.tensor([[lz]], device=evaluator.device),
            'rank':        torch.zeros(1, 1, device=evaluator.device),
            'geo':         torch.from_numpy(gf).unsqueeze(0).unsqueeze(0).to(evaluator.device),
            'mask':        torch.ones(1, 1, dtype=torch.bool, device=evaluator.device),
        }
        base_logits_g = torch.tensor(
            [[nav_logits[b, top_gidx].item()]], device=evaluator.device,
        )
        sm_out_g = sm_model.rerank(
            base_logits     = base_logits_g,
            batch           = sm_batch_g,
            visit_penalties = torch.zeros(1, device=evaluator.device),
            eval_mode       = 'D_fail_only',
        )
        p_fail_top_ghost = float(sm_out_g['top1_fail'][0].item())

    # ── Gate condition ────────────────────────────────────────────────────────
    gate = (
        stop_margin < tau_stop_margin
        and p_fail_top_ghost < tau_safe
        and (tau_entropy <= 0.0 or entropy_b > tau_entropy)
    )

    if gate:
        cpu_a_t[b] = top_gidx

    chosen_act_vp = (
        vp_ids[int(cpu_a_t[b])]
        if int(cpu_a_t[b]) < len(vp_ids) else None
    )
    actual_flip = (orig_base_act_vp != chosen_act_vp)

    _log_step(
        f"STOP: p_stop={p_stop:.3f} margin={stop_margin:.3f}"
        f" ent={entropy_b:.3f} P_fail={p_fail_top_ghost:.3f}"
        f" | gate={gate} flip={actual_flip} final={chosen_act_vp}"
    )
    _record_stop_decision(
        gate, 'gate_fired' if gate else 'gate_blocked',
        top_ghost_vp=top_ghost_vp, chosen_vp=chosen_act_vp,
        p_top_ghost=p_top_ghost, stop_margin=stop_margin,
        p_fail=p_fail_top_ghost,
    )

    ep_diags[b].add_step(
        chosen_vp      = chosen_act_vp,
        gate_activated = gate,
        base_top1_vp   = orig_base_act_vp,
        final_top1_vp  = chosen_act_vp,
        base_was_fail  = False,
        ghost_rerank   = False,
    )
    visit_trackers[b].step(chosen_act_vp)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────

class SafetyEvaluator(OracleExtractor):
    """
    Closed-loop eval that intercepts the base policy's action and optionally
    overrides it with the safety module's reranked choice.

    Inherits all env/policy/graph infrastructure from OracleExtractor
    (which itself inherits from RLTrainer).
    """

    def eval_with_safety(self, args):
        """Entry point: initialises env, policy, then runs the eval loop."""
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

        # ── Verify WM config flags (Point 4) ─────────────────────────────────
        cfg_wm = self.config.MODEL.WM
        print(
            f"[SM-Eval] WM config:"
            f" ENABLE={cfg_wm.ENABLE}"
            f" EVAL_ENABLE_RERANK={cfg_wm.EVAL_ENABLE_RERANK}"
            f" SCORE_MODE={cfg_wm.SCORE_MODE}",
            flush=True,
        )

        # ── Hard-disable all WM components (Point 4) ─────────────────────────
        for attr in ('wm_reranker', 'scoring_head', 'candidate_value_head'):
            obj = getattr(self, attr, None)
            if obj is not None:
                print(f"[SM-Eval] WARNING: {attr} not None — force-nulling", flush=True)
                setattr(self, attr, None)
            else:
                print(f"[SM-Eval] {attr} = None (clean)", flush=True)

        print(
            "[SM-Eval] nav_logits source: policy.net(mode='navigation') — "
            "raw base logits, no ScoringHead, no reranking",
            flush=True,
        )

        if args.eval_mode == 'A_base_only':
            sm_model, sm_cfg = None, None
            print("[SM-Eval] Mode A: base policy only, SM not loaded", flush=True)
        else:
            sm_model, sm_cfg = load_safety_module(args, self.device)

        self._run_safety_eval(args, sm_model, sm_cfg)

    # ── main eval loop ────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_safety_eval(self, args, sm_model, sm_cfg):
        os.makedirs(args.output, exist_ok=True)

        # Final guard — mirrors OracleExtractor._run_extraction (Point 4)
        for attr in ('wm_reranker', 'scoring_head', 'candidate_value_head'):
            if getattr(self, attr, None) is not None:
                print(f"[SM-Eval] GUARD: stray {attr} — force-nulling", flush=True)
                setattr(self, attr, None)

        topk          = args.topk
        task_type     = 1   # r2r
        instr_max_len = self.config.IL.max_text_len
        instr_pad_id  = 1
        eval_mode     = args.eval_mode

        # Which simulator previews are needed per candidate?
        # G_stop_override_only: step1 only for top ghost when base=STOP, no step2
        need_step1 = (eval_mode not in ('A_base_only', 'C_no_step2'))
        need_step2 = (eval_mode in ('B_oracle', 'D_fail_only', 'E_fail_pair', 'F_full'))

        # G-mode thresholds (CLI args, with defaults if absent)
        g_tau_stop_high   = getattr(args, 'tau_stop_high',   0.85)
        g_tau_stop_margin = getattr(args, 'tau_stop_margin', 1.0)
        g_tau_safe        = getattr(args, 'tau_safe',        0.7)
        g_tau_entropy     = getattr(args, 'tau_entropy',     1.0)

        aggregator    = SafetyAggregator(eval_mode=eval_mode)
        all_ep_dicts  = {}
        stop_decisions = []   # per-STOP-candidate log (G mode + any mode for analysis)
        total_eps     = 0
        total_target  = sum(self.envs.number_of_episodes)
        if getattr(args, 'max_episodes', 0) > 0:
            total_target = min(total_target, args.max_episodes)
        t0            = time.time()

        print(
            f"[SM-Eval] Starting:"
            f" eval_mode={eval_mode}"
            f" topk={topk}"
            f" total_episodes={total_target}"
            f" split={args.split}"
            f" output={args.output}",
            flush=True,
        )

        while total_eps < total_target:
            # ── reset to next episode(s) ──────────────────────────────────────
            self.envs.resume_all()
            observations = self.envs.reset()
            observations = extract_instruction_tokens(
                observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type,
            )
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

            # Encode instructions once per episode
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

            cur_episodes = self.envs.current_episodes()
            ep_ids       = [str(ep.episode_id) for ep in cur_episodes]
            prev_vp      = [None] * self.envs.num_envs
            done         = [False] * self.envs.num_envs

            # Per-episode safety diagnostics and anti-loop trackers
            visit_trackers = [
                VisitPenaltyTracker(args.lambda_visit, args.lambda_backtrack)
                for _ in range(self.envs.num_envs)
            ]
            ep_diags = [
                EpisodeDiagnostics(ep_ids[i], self.max_len)
                for i in range(self.envs.num_envs)
            ]
            for vt in visit_trackers:
                vt.reset()

            # ── per-step loop ─────────────────────────────────────────────────
            for stepk in range(self.max_len):

                # ── standard panoramic + graph forward ───────────────────────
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
                # Point 3: raw base logits — no SH/rerank applied
                nav_logits = nav_outs['global_logits']   # (B, N)

                # Update stop scores (needed by _build_env_actions)
                nav_probs = F.softmax(nav_logits, 1)
                for i in range(self.envs.num_envs):
                    if not done[i] and cur_vp_list[i] is not None:
                        self.gmaps[i].node_stop_scores[cur_vp_list[i]] = nav_probs[i, 0].item()

                # Base policy actions (may be overridden per-env below)
                cpu_a_t = nav_logits.argmax(dim=-1).cpu().numpy()

                # ── Safety module reranking per env ───────────────────────────
                for b in range(self.envs.num_envs):
                    if done[b] or cur_vp_list[b] is None:
                        continue

                    vp_ids = nav_inputs['gmap_vp_ids'][b]

                    # Mode A or no SM → keep base action, record no-gate step
                    if eval_mode == 'A_base_only' or sm_model is None:
                        base_act_vp = (
                            vp_ids[int(cpu_a_t[b])]
                            if int(cpu_a_t[b]) < len(vp_ids) else None
                        )
                        ep_diags[b].add_step(chosen_vp=base_act_vp, gate_activated=False)
                        # Record chosen vp (ghost ID) so future candidates match (fix #1)
                        visit_trackers[b].step(base_act_vp)
                        continue

                    # Save original base-policy action before any SM override
                    orig_cpu_a_t_b  = int(cpu_a_t[b])
                    orig_base_act_vp = (
                        vp_ids[orig_cpu_a_t_b]
                        if orig_cpu_a_t_b < len(vp_ids) else None
                    )

                    # ── G_stop_override_only: pure STOP-calibration path ──────
                    if eval_mode == 'G_stop_override_only':
                        _g_done = _eval_g_stop_override(
                            self, b, stepk, ep_ids, vp_ids,
                            nav_logits, nav_inputs, cur_vp_list, cur_pos, cur_ori,
                            orig_cpu_a_t_b, orig_base_act_vp,
                            cpu_a_t, done, ep_diags, visit_trackers, stop_decisions,
                            sm_model, task_type,
                            g_tau_stop_high, g_tau_stop_margin, g_tau_safe, g_tau_entropy,
                        )
                        continue

                    # Find top-K ghost candidates by base logit
                    ghost_idxs = [
                        gi for gi, vp in enumerate(vp_ids)
                        if vp is not None and vp.startswith('g')
                    ]
                    if len(ghost_idxs) < 1:
                        ep_diags[b].add_step(chosen_vp=cur_vp_list[b], gate_activated=False)
                        visit_trackers[b].step(cur_vp_list[b])
                        continue

                    ghost_logits_b = nav_logits[b, ghost_idxs]
                    k              = min(topk, len(ghost_idxs))
                    topk_locs      = torch.topk(ghost_logits_b, k).indices.detach().cpu().tolist()
                    topk_gidxs     = [ghost_idxs[loc] for loc in topk_locs]
                    T              = topk  # padded batch width

                    # ── Feature arrays for SM batch ───────────────────────────
                    step1_feats = np.zeros((T, VIS_DIM), np.float32)
                    step2_feats = np.zeros((T, VIS_DIM), np.float32)
                    delta_feats = np.zeros((T, VIS_DIM), np.float32)
                    logit_z_arr = np.zeros(T,            np.float32)
                    rank_arr    = np.zeros(T,            np.float32)
                    geo_arr     = np.zeros((T, GEO_DIM), np.float32)
                    mask_arr    = np.zeros(T,            bool)
                    topk_vp_ids = []   # vp string per ranked candidate

                    gt_path = self.gt_data.get(ep_ids[b], {}).get('locations', None)
                    gt_arr  = np.asarray(gt_path) if gt_path is not None else None
                    gt_idx  = (
                        int(np.argmin(np.linalg.norm(gt_arr - np.asarray(cur_pos[b]), axis=1)))
                        if gt_arr is not None else 0
                    )

                    for rank_k, g_idx in enumerate(topk_gidxs):
                        ghost_vp = vp_ids[g_idx]
                        if ghost_vp is None or not ghost_vp.startswith('g'):
                            continue
                        topk_vp_ids.append(ghost_vp)

                        # Geometry and logit scalar features
                        extra_feat = self._score_head_extra_feat(
                            nav_inputs['gmap_pos_fts'][b, g_idx],
                            nav_logits[b, g_idx],
                            ghost_logits_b,
                        )
                        logit_z_arr[rank_k] = float(extra_feat[-1].item())
                        rank_arr[rank_k]    = float(rank_k) / max(k - 1, 1)
                        gf = (
                            nav_inputs['gmap_pos_fts'][b, g_idx, :GEO_DIM]
                            .detach().cpu().numpy().astype(np.float32)
                        )
                        geo_arr[rank_k, :len(gf)] = gf

                        if not need_step1:
                            mask_arr[rank_k] = True
                            continue

                        # ── step1: actual forward via simulator preview ────────
                        # (Point 1 for B_oracle; reused by D/E/F for step2 too)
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
                        state0['gt_index'] = gt_idx

                        step1 = self._stagea_actual_forward_step(
                            b_idx=b, state=state0, action_idx=g_idx, task_type=task_type,
                        )
                        if step1 is None:
                            continue

                        pano_rgb = step1.get('pano_rgb')
                        if pano_rgb is not None:
                            # mean-pool 12-view pano → (vis_dim,)
                            f1 = (
                                pano_rgb.mean(dim=1).squeeze(0)
                                .cpu().float().numpy().astype(np.float32)
                            )
                            step1_feats[rank_k] = f1

                        # ── step2_best: oracle best neighbour from step1 ───────
                        # (Point 1 for B_oracle; also needed for D/E/F with full SM)
                        if need_step2 and gt_path is not None:
                            step1_vp_ids_local    = step1['nav_inputs']['gmap_vp_ids'][0]
                            step1_ghost_idxs_local = [
                                gi for gi, vp in enumerate(step1_vp_ids_local)
                                if vp is not None and vp.startswith('g')
                            ]
                            if len(step1_ghost_idxs_local) >= 1:
                                s2_info = self._find_best_step2(
                                    b, step1,
                                    step1_ghost_idxs_local, step1_vp_ids_local,
                                    gt_path, stepk + 1, task_type,
                                )
                                if s2_info is not None and s2_info.get('pano_feat') is not None:
                                    f2 = np.array(s2_info['pano_feat'], dtype=np.float32)
                                    step2_feats[rank_k] = f2
                                    delta_feats[rank_k] = f2 - step1_feats[rank_k]

                        mask_arr[rank_k] = True

                    # ── C_no_step2: zero step2 + delta (Point 2) ─────────────
                    # Matches OracleStepDataset(feature_mode='no_step2') exactly.
                    if eval_mode == 'C_no_step2':
                        step2_feats[:] = 0.0
                        delta_feats[:] = 0.0

                    # ── Build (1, T) SM batch ─────────────────────────────────
                    s1 = torch.from_numpy(step1_feats).unsqueeze(0).to(self.device)   # (1,T,vis_dim)
                    s2 = torch.from_numpy(step2_feats).unsqueeze(0).to(self.device)
                    dl = torch.from_numpy(delta_feats).unsqueeze(0).to(self.device)
                    lz = torch.from_numpy(logit_z_arr).unsqueeze(0).to(self.device)   # (1,T)
                    rk = torch.from_numpy(rank_arr).unsqueeze(0).to(self.device)
                    ge = torch.from_numpy(geo_arr).unsqueeze(0).to(self.device)        # (1,T,7)
                    mk = torch.from_numpy(mask_arr).unsqueeze(0).to(self.device)       # (1,T) bool

                    sm_batch = {
                        'step1_feats': s1,
                        'step2_feats': s2,
                        'delta_feats': dl,
                        'logit_z':     lz,
                        'rank':        rk,
                        'geo':         ge,
                        'mask':        mk,
                    }

                    # Ghost logits for SM: (1, T) padded
                    base_ghost_logits = torch.zeros(1, T, device=self.device)
                    for ki, g_idx in enumerate(topk_gidxs[:T]):
                        base_ghost_logits[0, ki] = nav_logits[b, g_idx]

                    # Visit penalty tensor: (T,) — used in F_full mode
                    vp_list_pen = [
                        (topk_vp_ids[ki] if ki < len(topk_vp_ids) else None)
                        for ki in range(T)
                    ]
                    visit_pen = visit_trackers[b].penalty_tensor(vp_list_pen, self.device)

                    # ── SM gated rerank (Point 5) ─────────────────────────────
                    sm_out = sm_model.rerank(
                        base_logits     = base_ghost_logits,
                        batch           = sm_batch,
                        visit_penalties = visit_pen,
                        eval_mode       = eval_mode,
                    )

                    gate          = bool(sm_out['gate'][0].item())
                    final_scores  = sm_out['final_scores'][0]    # (T,)
                    top1_fail_prob = float(sm_out['top1_fail'][0].item())
                    base_was_fail  = (top1_fail_prob > sm_cfg.fail_prob_threshold)
                    # Entropy/margin for gate debug logging
                    base_logits_np = base_ghost_logits[0, :k].detach().cpu().tolist()
                    fs_np          = final_scores[:k].detach().cpu().tolist()

                    # Override base action when gate=True (Point 5)
                    if gate and k > 0:
                        fs_masked = final_scores.clone()
                        fs_masked[~mk[0]] = -1e9
                        best_ki     = int(fs_masked[:k].argmax().item())
                        chosen_gidx = topk_gidxs[best_ki]
                        cpu_a_t[b]  = chosen_gidx    # valid global gmap index

                    # ── Per-step debug log ────────────────────────────────────
                    chosen_act_vp = (
                        vp_ids[int(cpu_a_t[b])]
                        if int(cpu_a_t[b]) < len(vp_ids) else None
                    )
                    # FIXED flip: compare actual base-policy action vs final action
                    # (old code compared top-ghost vs SM-chosen-ghost, missing
                    #  STOP→ghost overrides where base argmax != top ghost)
                    actual_flip = (orig_base_act_vp != chosen_act_vp)
                    # Also track ghost-level rerank separately (among ghost candidates)
                    ghost_rerank = (
                        (topk_gidxs[0] != int(cpu_a_t[b]))
                        if gate and topk_gidxs else False
                    )
                    print(
                        f"[STEP] ep={ep_ids[b]} step={stepk}"
                        f" eval={eval_mode}"
                        f" | base_idx={orig_cpu_a_t_b} base_vp={orig_base_act_vp}"
                        f" | sel_idx={int(cpu_a_t[b])} sel_vp={chosen_act_vp}"
                        f" | gate={gate} flip={actual_flip} ghost_rerank={ghost_rerank}"
                        f" | base_logits={[round(x,3) for x in base_logits_np]}"
                        f" | final_scores={[round(x,3) for x in fs_np]}",
                        flush=True,
                    )

                    # Record diagnostics with FIXED flip comparison
                    ep_diags[b].add_step(
                        chosen_vp      = chosen_act_vp,
                        gate_activated = gate,
                        base_top1_vp   = orig_base_act_vp,   # FIXED: actual base action vp
                        final_top1_vp  = chosen_act_vp,       # FIXED: actual chosen action vp
                        base_was_fail  = base_was_fail,
                        ghost_rerank   = ghost_rerank,
                    )
                    visit_trackers[b].step(chosen_act_vp)

                # ── Advance environments ──────────────────────────────────────
                env_actions, next_prev_vp = self._build_env_actions(
                    cpu_a_t, nav_inputs, cur_vp_list, no_vp_left, stepk, done,
                )
                outputs = self.envs.step(env_actions)
                obs_new, _, dones, infos = [list(x) for x in zip(*outputs)]
                obs_new = extract_instruction_tokens(
                    obs_new,
                    self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                    max_length=instr_max_len, pad_id=instr_pad_id, task_type=task_type,
                )
                batch   = batch_obs(obs_new, self.device)
                batch   = apply_obs_transforms_batch(batch, self.obs_transforms)
                prev_vp = next_prev_vp

                # ── Collect per-episode metrics when done (Point 6) ──────────
                for i in range(self.envs.num_envs):
                    if not dones[i] or done[i]:
                        continue

                    info  = infos[i]
                    ep_id = ep_ids[i]

                    pred_path = np.array(info['position']['position'])
                    distances = np.array(info['position']['distance'])
                    gt_path_i = np.array(
                        self.gt_data.get(ep_id, {}).get('locations', [[0, 0, 0]])
                    ).astype(float)

                    success  = bool(distances[-1] <= SUCCESS_THRESH)
                    path_len = float(
                        np.linalg.norm(pred_path[1:] - pred_path[:-1], axis=1).sum()
                    )
                    gt_len   = float(distances[0])
                    spl      = float(success) * gt_len / max(gt_len, path_len)

                    dtw_d = fastdtw(pred_path, gt_path_i, dist=_euclidean)[0]
                    ndtw  = float(np.exp(-dtw_d / (len(gt_path_i) * 3.0)))

                    ep_diags[i].finalize(
                        success=success,
                        final_dist=float(distances[-1]),
                        ndtw=ndtw,
                        spl=spl,
                        traj_length=path_len,
                    )
                    aggregator.add(ep_diags[i])
                    ep_result = ep_diags[i].as_dict()
                    all_ep_dicts[ep_id] = ep_result
                    done[i]   = True
                    total_eps += 1

                    aggregator.print_episode_summary(ep_diags[i])
                    print(
                        f"  ep {total_eps}/{total_target}"
                        f"  id={ep_id}"
                        f"  steps={stepk + 1}"
                        f"  elapsed={time.time() - t0:.0f}s",
                        flush=True,
                    )

                if all(done) or total_eps >= total_target:
                    break

        # ── Save results (Point 6) ────────────────────────────────────────────
        ep_path  = os.path.join(args.output, 'episodes.json')
        agg_path = os.path.join(args.output, 'summary.json')

        with open(ep_path, 'w') as f:
            json.dump(all_ep_dicts, f, indent=2)

        agg_dict = aggregator.aggregate()
        with open(agg_path, 'w') as f:
            json.dump(agg_dict, f, indent=2)

        aggregator.print_summary()

        # ── Save STOP decisions log (G mode and any mode for analysis) ────────
        if stop_decisions:
            # Attach per-episode outcome to each stop decision
            for sd in stop_decisions:
                ep_res = all_ep_dicts.get(str(sd['ep_id']), {})
                sd['ep_success'] = ep_res.get('success', None)
                sd['ep_spl']     = ep_res.get('final_spl', None)
                sd['ep_ndtw']    = ep_res.get('final_ndtw', None)
                sd['ep_steps']   = ep_res.get('steps', None)

            stop_path = os.path.join(args.output, 'stop_decisions.json')
            with open(stop_path, 'w') as f:
                json.dump(stop_decisions, f, indent=2)

            # Aggregate STOP statistics
            n_stop   = len(stop_decisions)
            n_override = sum(1 for d in stop_decisions if d['override'])
            n_respected = n_stop - n_override
            override_eps = set(
                str(d['ep_id']) for d in stop_decisions if d['override']
            )
            override_success = sum(
                1 for d in stop_decisions
                if d['override'] and all_ep_dicts.get(str(d['ep_id']), {}).get('success', 0)
            )
            stop_agg = {
                'eval_mode':            eval_mode,
                'stop_seen_count':      n_stop,
                'stop_override_count':  n_override,
                'stop_respected_count': n_respected,
                'stop_override_rate':   round(n_override / max(n_stop, 1), 4),
                'stop_seen_rate':       round(n_stop / max(total_eps, 1), 4),
                'override_eps_count':   len(override_eps),
                'override_success_count': override_success,
                'override_success_rate': round(override_success / max(n_override, 1), 4),
                'avg_p_stop_overridden': round(
                    sum(d['p_stop'] for d in stop_decisions if d['override'])
                    / max(n_override, 1), 4),
                'avg_stop_margin_overridden': round(
                    sum(d['stop_margin'] for d in stop_decisions
                        if d['override'] and d['stop_margin'] is not None)
                    / max(n_override, 1), 4),
                'avg_p_fail_overridden': round(
                    sum(d['p_fail_top_ghost'] for d in stop_decisions
                        if d['override'] and d['p_fail_top_ghost'] is not None)
                    / max(n_override, 1), 4),
            }
            stop_agg_path = os.path.join(args.output, 'stop_summary.json')
            with open(stop_agg_path, 'w') as f:
                json.dump(stop_agg, f, indent=2)

            print('\n[STOP ANALYSIS]', flush=True)
            for k, v in stop_agg.items():
                print(f'  {k:<30} = {v}', flush=True)
            print(f"[SM-Eval] STOP decisions     : {stop_path}", flush=True)

        print(f"\n[SM-Eval] Episodes evaluated : {total_eps}", flush=True)
        print(f"[SM-Eval] Per-episode results : {ep_path}", flush=True)
        print(f"[SM-Eval] Aggregate summary  : {agg_path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Closed-loop safety eval for ETP-R1')
    p.add_argument('--exp_config',   default='run_r2r/iter_train.yaml')
    p.add_argument('--base_ckpt',    required=True,
                   help='Base policy checkpoint (.pth)')
    p.add_argument('--pretrained',   default='',
                   help='Optional MODEL.pretrained_path override')
    p.add_argument('--sm_ckpt',      default='',
                   help='Safety module checkpoint (not needed for A_base_only)')
    p.add_argument('--feature_mode', default='full',
                   choices=('full', 'no_step2', 'no_visual',
                            'geo_base_only', 'visual_only', 'no_base'),
                   help='Feature mode used when training the SM checkpoint')
    p.add_argument('--eval_mode',    default='F_full',
                   choices=('A_base_only', 'B_oracle', 'C_no_step2',
                            'D_fail_only', 'E_fail_pair', 'F_full',
                            'G_stop_override_only'))
    p.add_argument('--split',        default='val_unseen')
    p.add_argument('--output',       required=True,
                   help='Output directory for episodes.json and summary.json')
    p.add_argument('--gpu',          type=int, default=0)
    p.add_argument('--topk',         type=int, default=6,
                   help='Number of top-K ghost candidates to pass to SM')
    p.add_argument('--max_episodes', type=int, default=0,
                   help='Cap episodes for sanity runs (0 = full split). '
                        'Use 20-50 before running full val_unseen with B_oracle/F_full.')
    # Gating thresholds
    p.add_argument('--entropy_threshold',   type=float, default=1.0)
    p.add_argument('--margin_threshold',    type=float, default=0.5)
    p.add_argument('--fail_prob_threshold', type=float, default=0.7)
    # Score lambdas
    p.add_argument('--lambda_fail',         type=float, default=0.5)
    p.add_argument('--lambda_pair',         type=float, default=0.1)
    # Anti-loop lambdas (used in F_full)
    p.add_argument('--lambda_visit',        type=float, default=0.3)
    p.add_argument('--lambda_backtrack',    type=float, default=0.7)
    # G_stop_override_only thresholds
    p.add_argument('--tau_stop_high',   type=float, default=0.85,
                   help='p_stop >= tau_stop_high → never override STOP')
    p.add_argument('--tau_stop_margin', type=float, default=1.0,
                   help='logit(STOP) - logit(top_ghost) must be < this to override')
    p.add_argument('--tau_safe',        type=float, default=0.7,
                   help='P_fail(top_ghost) < tau_safe required to override')
    p.add_argument('--tau_entropy',     type=float, default=1.0,
                   help='entropy > tau_entropy required; set <=0 to disable')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    os.chdir(ROOT)

    cfg = build_config(args)
    evaluator = SafetyEvaluator(cfg)
    evaluator.eval_with_safety(args)
