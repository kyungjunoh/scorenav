# Scoring Head & Joint Fine-Tuning Summary

## Architecture

### ScoringHead (`vlnce_baselines/models/etp/scoring_head.py`)

Ghost candidate scorer: predicts raw delta-nDTW for a given ghost node.

**Inputs:**
- `txt_embeds` (B, L, 768) — ETP BERT instruction tokens
- `txt_masks` (B, L)
- `ghost_etp` (B, 768) — ETPNav cross-modal embedding of the ghost node
- `extra_feats` (B, 8) — [pos_fts (7-dim) | base_logit_z (1-dim)]

**Structure:** MLP only (no cross-attention)
```
x = cat([ghost_etp, mean_pool(txt), extra_feats])   # (B, 768+768+8)
pred = Linear(1544→256) → LN → GELU → Dropout → Linear(256→1)
```
ghost_etp already encodes instruction+gmap context from ETPNav, so cross-attention is redundant.

**Config keys:** `SH_HIDDEN_DIM=256`, `SH_DROPOUT=0.1`, `SH_ETP_DIM=768`, `SH_EXTRA_FEAT_DIM=8`

**Loss:** MSE regression
```
L_sh = MSE(pred_logit, target_score)
```

**Training target** (teacher action ghost only, coordinate-based):
```
baseline_ndtw = nDTW([cur_pos, cur_pos], gt_path)          # stay-in-place
next_ndtw     = nDTW([cur_pos, teacher_ghost_pos], gt_path) # coordinate only
target_score  = next_ndtw - baseline_ndtw                   # raw delta nDTW
```
- Raw delta (no normalization at train time). Eval reranker applies zscore+etp_std.
- Teacher action ghost only — single sample per step, no simulator preview needed.

---

### ScoringReranker (`vlnce_baselines/models/etp/scoring_reranker.py`)

Eval-time logit bonus. Two modes: `sh_score` (learned) and `oracle_ndtw` (upper-bound).

**sh_score formula** (matches oracle normalization):
```
z       = (pred_scores - median) / (1.4826 * MAD)   # robust z-score (no tanh)
etp_std = ghost_logits.std()
bonus   = lambda_fusion * z * etp_std
Final_Logit = Base_Logit + bonus
```

- Applied only to ghost nodes, restricted to top-k by base logit (`RERANK_TOPK=4`)
- Config keys: `LAMBDA_FUSION=0.25`, `RERANK_TOPK=4`

---

## Training Modes

### Phase 1 — SH Only (`TRAIN_SCORE_HEAD=True`, `JOINT_SCORE_FT=False`)

- ETPNav base policy fully frozen
- Only `ScoringHead` learns via MSE on raw delta-nDTW targets
- Optimizer: Adam, `SH_LR=3e-5`, `SH_UPDATE_STEPS=2` updates per rollout step

### Phase 2 (J1) — Joint Fine-Tuning (`JOINT_SCORE_FT=True`)

**Freeze/Unfreeze:**
- Freeze: entire `self.policy` (image encoder, waypoint predictor stay frozen)
- Unfreeze: all of `vln_bert` + `scoring_head`

**Per-module learning rates:**
| Module | Key | Default |
|--------|-----|---------|
| score_head | `JOINT_SH_LR` | 1e-4 |
| global_sap_head (action head) | `JOINT_ACTION_LR` | 1e-4 |
| gmap embeddings | `JOINT_GMAP_LR` | 1e-5 |
| x_layers (all CrossmodalEncoder) | `JOINT_FUSION_LR` | 1e-5 |
| graph cross-attn + residual transform | `JOINT_FUSION_LR` | 1e-5 |
| remaining vln_bert params | `JOINT_FUSION_LR` | 1e-5 |

**Loss:**
```
L_total = L_nav + SCORE_ALPHA * L_sh
```
- `L_nav`: DAgger imitation loss (cross-entropy on action logits)
- `L_sh`: MSE regression on raw delta-nDTW (teacher action ghost, coordinate-based)
- Config keys: `SCORE_ALPHA=1.0`

**Optimizer:** AdamW, unified `JOINT_LR=1e-5` for all modules, cosine decay + warmup (`JOINT_WARMUP_ITERS=50`, `JOINT_GRAD_CLIP=1.0`)

---

## Oracle nDTW Reranker (`oracle_ndtw` mode)

Upper-bound analysis: rerank ghost candidates using ground-truth path nDTW instead of a learned model. No training required. Purpose: measure the theoretical ceiling of ghost reranking.

### Score mode

`MODEL.WM.SCORE_MODE oracle_ndtw`

Branch in `ScoringReranker.rerank()` → `_rerank_oracle_ndtw()`.

### Bonus formula

```
baseline_ndtw = nDTW([cur_pos, cur_pos], gt_path[gt_index:])   # stay-in-place reference
delta[g]      = nDTW(ghost_path[g]) - baseline_ndtw            # improvement over not moving
z             = (delta - median) / (1.4826 * MAD)              # robust z-score (no tanh)
etp_std       = ghost_logits.std()                              # logit-space scale
bonus[b, g]   = lambda_fusion * etp_std * z[g]
Final_Logit   = Base_Logit + bonus
```

- **Score:** delta nDTW — positive means ghost moves toward gt path, negative means away.
- **Normalization:** robust z-score only (no tanh). Large outliers have proportionally more impact.
- **Scale:** `etp_std` puts bonus in the same range as logit differences.
- If all deltas are identical (MAD < 1e-6), bonus = 0 for all.

> delta vs absolute nDTW produces identical oracle eval results under zscore (subtracting a constant shifts all scores equally, disappears after centering). Delta is used for consistency with the training target formulation.

### Horizon variants

**horizon=1** (coordinate-only, 0 previews):
```
pred_path = [cur_pos, ghost_aug_pos[ghost_vp]]
```

**horizon=2** (1 real preview + 1 coordinate step):
```
step1: actual simulator preview → _scoring_actual_forward_step()
step2: argmax ghost from step1 nav graph → ghost_aug_pos coordinate
pred_path = [cur_pos, ghost_pos, best_step2_ghost_pos]
```
Falls back to horizon=1 path if step1 preview fails (ghost not in `ghost_fronts`).

### Config keys

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.SCORE_MODE` | `oracle_ndtw` | Enable this mode |
| `MODEL.WM.RERANK_TOPK` | `4` | Top-k ghosts to rerank |
| `MODEL.WM.HORIZON` | `1` | 1=coordinate-only, 2=step1 preview+step2 coord |
| `MODEL.WM.LAMBDA_FUSION` | `1.0` | Bonus scale (multiplied by etp_std) |
| `MODEL.WM.EVAL_ENABLE_RERANK` | `True` | Must be True to activate reranker |
| `MODEL.WM.ENABLE` | `True` | Must be True to activate WM module |

---

## Key Files

| File | Role |
|------|------|
| `vlnce_baselines/models/etp/scoring_head.py` | ScoringHead module + MSE loss |
| `vlnce_baselines/models/etp/scoring_reranker.py` | Eval-time reranker (sh_score + oracle_ndtw) |
| `vlnce_baselines/ss_trainer_ETP_R1.py` | Training loop (Phase 1 + J1), target collection |
| `vlnce_baselines/config/default.py` | All config defaults (`MODEL.WM.*`) |
| `run_train_J1.sh` | J1 training launch script |
| `run_eval_J1.sh` | J1 eval with lambda sweep |
