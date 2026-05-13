#!/usr/bin/env python3
"""
Train Safety Module offline on extracted oracle dataset shards.

Pipeline:
  - Load oracle shards  (shard_*.pkl from preextract_oracle_dataset.py)
  - Split by episode ID into train / val  (no step-level leakage)
  - Train: CandidateEncoder + FailHead + PairHead
  - Val:   fail accuracy, fail AUROC, pairwise accuracy (strong/weak),
           simulated gate activation rate, top1-flip rate, fail-prune rate

Ablations (--ablation):
  fail_only  — A: failure detection only
  pair_only  — B: ranking loss only
  full       — C: failure + pairwise (default)
  gated      — D: same as full; eval also logs gate stats

Usage:
  python scripts/train_safety_module.py \\
      --oracle_dir  data/oracle_dataset/val_unseen_k6_n100 \\
      --output_dir  data/safety_module/run_v1 \\
      --ablation    full \\
      --epochs      50
"""

import argparse
import glob
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Load SafetyModule directly to avoid triggering vlnce_baselines/__init__.py
# (which chains into habitat_sim and requires GPU hardware to be present).
import importlib.util as _ilu
_sm_spec = _ilu.spec_from_file_location(
    "vlnce_baselines.models.safety_module",
    os.path.join(ROOT, "vlnce_baselines", "models", "safety_module.py"),
)
_sm_mod = _ilu.module_from_spec(_sm_spec)
sys.modules["vlnce_baselines.models.safety_module"] = _sm_mod   # must register before exec
_sm_spec.loader.exec_module(_sm_mod)
SafetyModule       = _sm_mod.SafetyModule
SafetyModuleConfig = _sm_mod.SafetyModuleConfig

try:
    from sklearn.metrics import roc_auc_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_shards(shard_dir: str):
    paths = sorted(glob.glob(os.path.join(shard_dir, 'shard_*.pkl')))
    if not paths:
        raise FileNotFoundError(f"No shard_*.pkl in {shard_dir}")
    records = []
    for p in paths:
        with open(p, 'rb') as f:
            records.extend(pickle.load(f))
    print(f"Loaded {len(records)} records from {len(paths)} shard(s) in {shard_dir}")
    return records


def detect_vis_dim(records, default=512) -> int:
    for r in records:
        for c in r.get('candidates', []):
            f = c.get('step1_pano_feat')
            if f is not None:
                dim = len(np.asarray(f))
                print(f"Auto-detected vis_dim={dim}")
                return dim
    print(f"Could not detect vis_dim; using default={default}")
    return default


def compute_fail_pos_weight(records, topk=6) -> float:
    n_fail = n_nonfail = 0
    for r in records:
        for c in r.get('candidates', [])[:topk]:
            if c.get('label') == 'FAIL':
                n_fail += 1
            else:
                n_nonfail += 1
    if n_fail == 0:
        return 1.0
    w = n_nonfail / n_fail
    print(f"Class balance: FAIL={n_fail} NON-FAIL={n_nonfail}  → fail_pos_weight={w:.3f}")
    return w


FEATURE_MODES = ('full', 'no_step2', 'no_visual', 'geo_base_only', 'visual_only', 'no_base')


class OracleStepDataset(Dataset):
    """One item = one timestep (up to topk candidates, padded).

    feature_mode applies zero-masking so the model is retrained on exactly the
    features it will see at inference — not just zeroed at eval time.

    Modes:
      full          — all features (baseline)
      no_step2      — zero step2_feats + delta_feats
      no_visual     — zero step1 + step2 + delta  (alias: geo_base_only)
      geo_base_only — same as no_visual
      visual_only   — zero geo + logit_z + rank
      no_base       — zero logit_z + rank
    """

    def __init__(self, records, topk: int = 6, vis_dim: int = 512,
                 normalize_feats: bool = False, feature_mode: str = 'full'):
        assert feature_mode in FEATURE_MODES, f"Unknown feature_mode: {feature_mode}"
        self.records       = records
        self.topk          = topk
        self.vis_dim       = vis_dim
        self.normalize     = normalize_feats
        self.feature_mode  = feature_mode
        self.max_pairs     = topk * (topk - 1) // 2

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec   = self.records[idx]
        cands = rec['candidates']
        K     = min(len(cands), self.topk)
        T     = self.topk
        P     = self.max_pairs
        D     = self.vis_dim

        step1      = np.zeros((T, D), np.float32)
        step2      = np.zeros((T, D), np.float32)
        delta      = np.zeros((T, D), np.float32)
        base_logit = np.zeros(T,      np.float32)
        logit_z    = np.zeros(T,      np.float32)
        rank       = np.zeros(T,      np.float32)
        geo        = np.zeros((T, 7), np.float32)
        fail_lbl   = np.full(T, -1,   np.int64)
        cand_mask  = np.zeros(T,      bool)

        for k, cand in enumerate(cands[:K]):
            s1_raw = cand.get('step1_pano_feat')
            if s1_raw is not None:
                s1 = np.asarray(s1_raw, np.float32)
                if self.normalize:
                    n = np.linalg.norm(s1)
                    if n > 0: s1 = s1 / n
                step1[k] = s1

            s2_info = cand.get('step2_best')
            if s2_info is not None:
                s2_raw = s2_info.get('pano_feat')
                if s2_raw is not None:
                    s2 = np.asarray(s2_raw, np.float32)
                    if self.normalize:
                        n = np.linalg.norm(s2)
                        if n > 0: s2 = s2 / n
                    step2[k] = s2
                    delta[k] = s2 - step1[k]

            base_logit[k] = float(cand.get('base_logit', 0.0))
            logit_z[k]    = float(cand.get('logit_z', 0.0))
            rank[k]       = float(cand.get('rank', k)) / max(T - 1, 1)

            pf = cand.get('pos_fts')
            if pf is not None:
                arr = np.asarray(pf[:7], np.float32)
                geo[k, :len(arr)] = arr

            fail_lbl[k]  = 1 if cand.get('label') == 'FAIL' else 0
            cand_mask[k] = True

        # ── pairwise ─────────────────────────────────────────────────────────
        pairs     = rec.get('pairwise', [])
        pair_i    = np.full(P, -1, np.int64)
        pair_j    = np.full(P, -1, np.int64)
        pair_gt   = np.zeros(P,    np.float32)
        pair_wt   = np.zeros(P,    np.float32)
        pair_mask = np.zeros(P,    bool)

        for p_idx, pair in enumerate(pairs[:P]):
            i, j = int(pair['i']), int(pair['j'])
            if i >= K or j >= K:
                continue
            pair_i[p_idx]    = i
            pair_j[p_idx]    = j
            pair_gt[p_idx]   = 1.0 if pair.get('i_better', False) else 0.0
            pair_wt[p_idx]   = 1.0 if pair.get('strength') == 'strong' else 0.3
            pair_mask[p_idx] = True

        # ── feature knockout zero-masking ────────────────────────────────────
        fm = self.feature_mode
        if fm == 'no_step2':
            step2[:] = 0.0
            delta[:] = 0.0
        elif fm in ('no_visual', 'geo_base_only'):
            step1[:] = 0.0
            step2[:] = 0.0
            delta[:] = 0.0
        elif fm == 'visual_only':
            geo[:]     = 0.0
            logit_z[:] = 0.0
            rank[:]    = 0.0
        elif fm == 'no_base':
            logit_z[:] = 0.0
            rank[:]    = 0.0
        # 'full': no masking

        return {
            'step1_feats': torch.from_numpy(step1),
            'step2_feats': torch.from_numpy(step2),
            'delta_feats': torch.from_numpy(delta),
            'base_logit':  torch.from_numpy(base_logit),
            'logit_z':     torch.from_numpy(logit_z),
            'rank':        torch.from_numpy(rank),
            'geo':         torch.from_numpy(geo),
            'fail_labels': torch.from_numpy(fail_lbl),
            'mask':        torch.from_numpy(cand_mask),
            'pair_i':      torch.from_numpy(pair_i),
            'pair_j':      torch.from_numpy(pair_j),
            'pair_gt':     torch.from_numpy(pair_gt),
            'pair_weight': torch.from_numpy(pair_wt),
            'pair_mask':   torch.from_numpy(pair_mask),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Train / eval
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, device, scaler, log_every):
    model.train()
    running = defaultdict(float)
    n = 0

    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            out    = model(batch)
            losses = model.compute_loss(out, batch)

        if scaler is not None:
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        optimizer.zero_grad()
        if scheduler is not None:
            scheduler.step()

        for k, v in losses.items():
            running[k] += v.item()
        n += 1

        if log_every > 0 and (step + 1) % log_every == 0:
            lr  = optimizer.param_groups[0]['lr']
            avg = {k: v / n for k, v in running.items()}
            parts = [
                f"step={step+1}",
                f"loss={avg['total']:.4f}",
            ]
            if 'fail'        in avg: parts.append(f"fail={avg['fail']:.4f}")
            if 'pair_strong' in avg: parts.append(f"pair_s={avg['pair_strong']:.4f}")
            if 'pair_weak'   in avg: parts.append(f"pair_w={avg['pair_weak']:.4f}")
            parts.append(f"lr={lr:.2e}")
            print(f"  [train] {' | '.join(parts)}", flush=True)

    return {k: v / max(n, 1) for k, v in running.items()}


@torch.no_grad()
def evaluate(model, loader, device, sm_cfg):
    model.eval()

    all_fail_logit = []
    all_fail_label = []
    all_pair_logit = []
    all_pair_gt    = []
    all_pair_wt    = []
    loss_acc       = defaultdict(float)
    gate_on = gate_tot = 0
    flip_n = flip_d = 0
    prune_n = prune_d = 0
    n_batches = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out   = model(batch)
        losses = model.compute_loss(out, batch)

        for k, v in losses.items():
            loss_acc[k] += v.item()
        n_batches += 1

        # ── fail metrics ─────────────────────────────────────────────────────
        fmask = batch['mask'] & (batch['fail_labels'] >= 0)
        all_fail_logit.append(out['fail_logit'][fmask].cpu())
        all_fail_label.append(batch['fail_labels'][fmask].cpu())

        # ── pair metrics ─────────────────────────────────────────────────────
        scores = out['pair_score']                              # (B, K)
        pi     = batch['pair_i'].clamp(min=0)
        pj     = batch['pair_j'].clamp(min=0)
        lp     = scores.gather(1, pi) - scores.gather(1, pj)  # (B, P)
        pm     = batch['pair_mask']
        all_pair_logit.append(lp[pm].cpu())
        all_pair_gt.append(batch['pair_gt'][pm].cpu())
        all_pair_wt.append(batch['pair_weight'][pm].cpu())

        # ── simulated gating ─────────────────────────────────────────────────
        if sm_cfg.ablation in ('full', 'gated'):
            bl        = batch['base_logit']                    # (B, K)
            mask      = batch['mask']
            fail_prob = torch.sigmoid(out['fail_logit'])
            pair_sc   = out['pair_score']
            eps       = 1e-6

            bl_m      = bl.masked_fill(~mask, -1e9)
            probs     = F.softmax(bl_m, dim=-1)
            entropy   = -(probs * (probs + eps).log()).sum(-1)
            srt       = bl_m.sort(dim=-1, descending=True).values
            margin    = srt[:, 0] - srt[:, 1]
            top1_idx  = bl_m.argmax(dim=-1)                    # (B,)
            top1_fp   = fail_prob.gather(1, top1_idx.unsqueeze(1)).squeeze(1)

            gate = (
                (entropy > sm_cfg.entropy_threshold)   |
                (margin  < sm_cfg.margin_threshold)     |
                (top1_fp > sm_cfg.fail_prob_threshold)
            )
            gate_on  += gate.sum().item()
            gate_tot += gate.shape[0]

            # Top-1 flip after reranking (simulate final_score)
            lf  = sm_cfg.lambda_fail
            lp_ = sm_cfg.lambda_pair
            log_safety  = lf * (1.0 - fail_prob + eps).log()
            ps_min = pair_sc.min(-1, keepdim=True).values
            ps_max = pair_sc.max(-1, keepdim=True).values
            ps_norm = (pair_sc - ps_min) / (ps_max - ps_min + eps)
            final = F.log_softmax(bl, dim=-1) + log_safety + lp_ * ps_norm
            gate_exp = gate.unsqueeze(1).expand_as(final)
            final = torch.where(gate_exp, final, bl)

            base_top1  = bl_m.argmax(dim=-1)
            final_top1 = final.masked_fill(~mask, -1e9).argmax(dim=-1)
            flipped    = (base_top1 != final_top1) & gate
            flip_n    += flipped.sum().item()
            flip_d    += gate.sum().item()

            # Fail-pruning: top1 was FAIL and got displaced
            B = bl.shape[0]
            arange_B = torch.arange(B, device=bl.device)
            t1_fail = batch['fail_labels'][arange_B, base_top1]         # (B,)
            t1_is_fail = (t1_fail == 1) & mask[arange_B, base_top1]
            pruned   = t1_is_fail & flipped
            prune_n += pruned.sum().item()
            prune_d += t1_is_fail.sum().item()

    # ── aggregate ─────────────────────────────────────────────────────────────
    fail_logit = torch.cat(all_fail_logit) if all_fail_logit else torch.zeros(0)
    fail_label = torch.cat(all_fail_label) if all_fail_label else torch.zeros(0)
    pair_logit = torch.cat(all_pair_logit) if all_pair_logit else torch.zeros(0)
    pair_gt    = torch.cat(all_pair_gt)    if all_pair_gt    else torch.zeros(0)
    pair_wt    = torch.cat(all_pair_wt)    if all_pair_wt    else torch.zeros(0)

    m: dict = {}

    # Fail
    if len(fail_logit) > 0:
        fail_pred = (fail_logit > 0).long()
        m['fail_acc'] = (fail_pred == fail_label).float().mean().item()
        if HAS_SKLEARN and len(fail_label.unique()) > 1:
            try:
                m['fail_auroc'] = float(roc_auc_score(
                    fail_label.numpy(), fail_logit.numpy()
                ))
            except Exception:
                m['fail_auroc'] = 0.0
        else:
            m['fail_auroc'] = 0.0
    else:
        m['fail_acc'] = m['fail_auroc'] = 0.0

    # Pair
    if len(pair_logit) > 0:
        pred    = (pair_logit > 0).float()
        correct = (pred == pair_gt)
        strong  = pair_wt >= 0.9
        weak    = ~strong
        m['pair_acc_all']    = correct.float().mean().item()
        m['pair_acc_strong'] = correct[strong].float().mean().item() if strong.any() else 0.0
        m['pair_acc_weak']   = correct[weak].float().mean().item()   if weak.any()   else 0.0
        m['n_pairs_strong']  = int(strong.sum())
        m['n_pairs_weak']    = int(weak.sum())
    else:
        m.update(pair_acc_all=0.0, pair_acc_strong=0.0, pair_acc_weak=0.0,
                 n_pairs_strong=0, n_pairs_weak=0)

    # Gate / flip / prune
    m['gate_rate']  = gate_on  / max(gate_tot, 1)
    m['flip_rate']  = flip_n   / max(flip_d,   1)
    m['prune_rate'] = prune_n  / max(prune_d,  1)

    # Losses
    for k, v in loss_acc.items():
        m[f'loss_{k}'] = v / max(n_batches, 1)

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Safety Module on oracle shards")

    # Data
    p.add_argument('--oracle_dir',      required=True)
    p.add_argument('--output_dir',      required=True)
    p.add_argument('--val_split',       type=float, default=0.2)
    p.add_argument('--normalize_feats', action='store_true')
    p.add_argument('--topk',            type=int,   default=6)
    p.add_argument('--feature_mode',    default='full', choices=list(FEATURE_MODES),
                   help='Feature knockout mode (zero-masks selected groups at train AND eval)')

    # Model
    p.add_argument('--vis_dim',    type=int,   default=0,
                   help='0 = auto-detect from data')
    p.add_argument('--instr_dim',  type=int,   default=0)
    p.add_argument('--geo_dim',    type=int,   default=7)
    p.add_argument('--hidden_dim', type=int,   default=256)
    p.add_argument('--dropout',    type=float, default=0.1)

    # Loss / ablation
    p.add_argument('--ablation', default='full',
                   choices=['full', 'fail_only', 'pair_only', 'gated'])
    p.add_argument('--w_fail',        type=float, default=1.0)
    p.add_argument('--w_pair_strong', type=float, default=0.3)
    p.add_argument('--w_pair_weak',   type=float, default=0.1)
    p.add_argument('--fail_pos_weight', type=float, default=0.0,
                   help='0 = auto (n_nonfail/n_fail)')

    # Training
    p.add_argument('--epochs',       type=int,   default=50)
    p.add_argument('--batch_size',   type=int,   default=64)
    p.add_argument('--lr',           type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--warmup_steps', type=int,   default=200)
    p.add_argument('--num_workers',  type=int,   default=4)
    p.add_argument('--seed',         type=int,   default=42)
    p.add_argument('--device',       default='cuda')
    p.add_argument('--fp16',         action='store_true')
    p.add_argument('--log_every',    type=int,   default=50)
    p.add_argument('--save_every',   type=int,   default=5)

    # Inference thresholds (for gating simulation in eval)
    p.add_argument('--entropy_threshold',   type=float, default=1.0)
    p.add_argument('--margin_threshold',    type=float, default=0.5)
    p.add_argument('--fail_prob_threshold', type=float, default=0.7)
    p.add_argument('--lambda_fail',         type=float, default=0.5)
    p.add_argument('--lambda_pair',         type=float, default=0.1)

    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(
        args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    )

    # ── Load ─────────────────────────────────────────────────────────────────
    records = load_shards(args.oracle_dir)

    vis_dim = args.vis_dim if args.vis_dim > 0 else detect_vis_dim(records)
    fail_pos_w = (
        args.fail_pos_weight if args.fail_pos_weight > 0
        else compute_fail_pos_weight(records, args.topk)
    )

    # ── Train/val split by episode ID ─────────────────────────────────────────
    ep_ids = sorted({r['ep_id'] for r in records})
    rng = random.Random(args.seed)
    rng.shuffle(ep_ids)
    n_val   = max(1, int(len(ep_ids) * args.val_split))
    val_set = set(ep_ids[-n_val:])
    trn_set = set(ep_ids[:-n_val])

    trn_records = [r for r in records if r['ep_id'] in trn_set]
    val_records = [r for r in records if r['ep_id'] in val_set]
    print(
        f"Split: {len(trn_records)} train / {len(val_records)} val steps  "
        f"({len(trn_set)}/{len(val_set)} episodes)",
        flush=True,
    )

    # ── Datasets ─────────────────────────────────────────────────────────────
    print(f"Feature mode: {args.feature_mode}", flush=True)
    trn_ds = OracleStepDataset(trn_records, args.topk, vis_dim, args.normalize_feats,
                               feature_mode=args.feature_mode)
    val_ds = OracleStepDataset(val_records, args.topk, vis_dim, args.normalize_feats,
                               feature_mode=args.feature_mode)

    trn_loader = DataLoader(trn_ds, args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    sm_cfg = SafetyModuleConfig(
        vis_dim          = vis_dim,
        instr_dim        = args.instr_dim,
        geo_dim          = args.geo_dim,
        hidden_dim       = args.hidden_dim,
        dropout          = args.dropout,
        w_fail           = args.w_fail,
        w_pair_strong    = args.w_pair_strong,
        w_pair_weak      = args.w_pair_weak,
        fail_pos_weight  = fail_pos_w,
        ablation         = args.ablation,
        entropy_threshold   = args.entropy_threshold,
        margin_threshold    = args.margin_threshold,
        fail_prob_threshold = args.fail_prob_threshold,
        lambda_fail      = args.lambda_fail,
        lambda_pair      = args.lambda_pair,
    )
    model  = SafetyModule(sm_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"SafetyModule: {n_params:,} params  "
        f"vis_dim={vis_dim}  hidden={args.hidden_dim}  "
        f"ablation={args.ablation}  feature_mode={args.feature_mode}  "
        f"fail_pos_w={fail_pos_w:.3f}",
        flush=True,
    )

    # ── Optimizer + schedule ──────────────────────────────────────────────────
    optimizer    = torch.optim.AdamW(model.parameters(),
                                     lr=args.lr, weight_decay=args.weight_decay)
    total_steps  = len(trn_loader) * args.epochs
    warmup_steps = args.warmup_steps

    def _lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler    = (torch.cuda.amp.GradScaler()
                 if args.fp16 and torch.cuda.is_available() else None)

    # ── Save config ───────────────────────────────────────────────────────────
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump({**vars(args), 'vis_dim_actual': vis_dim,
                   'fail_pos_weight_actual': fail_pos_w}, f, indent=2)

    log_path    = os.path.join(args.output_dir, 'train_log.jsonl')
    best_metric = -1.0
    best_epoch  = -1
    last_ckpt   = None

    print(f"\n[train] epochs={args.epochs}  lr={args.lr}  batch={args.batch_size}",
          flush=True)
    print(f"[train] output → {args.output_dir}\n", flush=True)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        trn_m = train_one_epoch(
            model, trn_loader, optimizer, scheduler, device, scaler, args.log_every,
        )
        val_m = evaluate(model, val_loader, device, sm_cfg)
        elapsed = time.time() - t0

        # Primary metric: pair_acc_strong (or fail_auroc for fail_only)
        primary = (val_m.get('fail_auroc', 0.0)
                   if args.ablation == 'fail_only'
                   else val_m.get('pair_acc_strong', 0.0))

        is_best = primary > best_metric

        # ── Epoch log line ────────────────────────────────────────────────────
        print(
            f"[Epoch {epoch:3d}/{args.epochs}] {elapsed:.0f}s"
            f"  trn={trn_m.get('total', 0):.4f}"
            f"  val={val_m.get('loss_total', 0):.4f}"
            f"  fail_acc={val_m.get('fail_acc', 0):.3f}"
            f"  fail_auc={val_m.get('fail_auroc', 0):.3f}"
            f"  pair_s={val_m.get('pair_acc_strong', 0):.3f}"
            f"  pair_w={val_m.get('pair_acc_weak', 0):.3f}"
            f"  gate%={val_m.get('gate_rate', 0):.1%}"
            f"  flip%={val_m.get('flip_rate', 0):.1%}"
            f"  prune%={val_m.get('prune_rate', 0):.1%}"
            + ("  ★ best" if is_best else ""),
            flush=True,
        )

        log_entry = {
            'epoch': epoch, 'elapsed_s': elapsed,
            **{f'trn_{k}': v for k, v in trn_m.items()},
            **{f'val_{k}': v for k, v in val_m.items()},
        }
        with open(log_path, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

        # ── Checkpoint ────────────────────────────────────────────────────────
        last_ckpt = {
            'epoch': epoch, 'cfg': sm_cfg.__dict__,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'val_metrics': val_m,
        }
        if is_best:
            best_metric = primary
            best_epoch  = epoch
            torch.save(last_ckpt, os.path.join(args.output_dir, 'best.pth'))
            print(f"  → saved best  (epoch={epoch}  metric={primary:.4f})", flush=True)

        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(last_ckpt,
                       os.path.join(args.output_dir, f'ckpt_e{epoch:03d}.pth'))

    if last_ckpt is not None:
        torch.save(last_ckpt, os.path.join(args.output_dir, 'last.pth'))

    print(f"\nDone. best_epoch={best_epoch}  best_metric={best_metric:.4f}", flush=True)


if __name__ == '__main__':
    main()
