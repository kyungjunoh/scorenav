# Scoring Head & Joint Fine-Tuning Summary

## Architecture

### ScoringHead (`vlnce_baselines/models/etp/scoring_head.py`)

Ghost candidate scorer: predicts ranking logit for each ghost node.

**Inputs (per ghost, batched as K):**
- `txt_embeds` (K, L, 768) — ETP BERT instruction tokens
- `txt_masks` (K, L)
- `ghost_etp` (K, 768) — ETPNav cross-modal embedding of the ghost node
- `extra_feats` (K, 7) — pos_fts only (relative distance, direction, etc.)

**Structure:** MLP only (no cross-attention)
```
x = cat([ghost_etp, mean_pool(txt), extra_feats])   # (K, 768+768+7)
pred = Linear(1543→256) → LN → GELU → Dropout → Linear(256→1)
```
ghost_etp already encodes instruction+gmap context from ETPNav, so cross-attention is redundant.

**Config keys:** `SH_HIDDEN_DIM=256`, `SH_DROPOUT=0.1`, `SH_ETP_DIM=768`, `SH_EXTRA_FEAT_DIM=7`

**Loss:** KL divergence ranking over top-k ghosts
```
baseline    = nDTW([cur_pos, cur_pos], gt_path)
delta[g]    = nDTW([cur_pos, ghost_pos[g]], gt_path) - baseline   # coordinate-only
delta_z     = (delta - median(delta)) / (1.4826 * MAD(delta) + eps)

target_prob  = softmax(delta_z / T_target, dim=-1)
pred_logprob = log_softmax(pred / T_pred, dim=-1)
L_sh         = KL(target_prob || pred_prob)
```
- Top-k ghosts selected by base logit (`TRAIN_SCORE_TOPK=4`)
- No simulator preview — coordinate-only oracle delta
- Config keys: `SH_T_TARGET=1.0`, `SH_T_PRED=1.0`

---

### ScoringReranker (`vlnce_baselines/models/etp/scoring_reranker.py`)

Eval-time logit bonus. Two modes: `sh_score` (learned) and `oracle_ndtw` (upper-bound).

**sh_score formula:**
```
z       = (pred_scores - median) / (1.4826 * MAD)   # robust z-score (no tanh)
etp_std = ghost_logits.std()
bonus   = lambda_fusion * z * etp_std
Final_Logit = Base_Logit + bonus
```

- Applied only to ghost nodes, restricted to top-k by base logit (`RERANK_TOPK=4`)
- Config keys: `LAMBDA_FUSION=0.25`, `RERANK_TOPK=4`

**Eval diagnostics** (`diagnose_sh()`, runs regardless of `EVAL_ENABLE_RERANK`):
- `spearman_pred_oracle`: Spearman(pred, oracle_delta) over top-k
- `top1_match_rate`: pred top-1 == oracle top-1
- `pred_top1_delta_gain`: oracle_delta[pred top-1] − oracle_delta[base top-1]
- `pred_top1_oracle_delta` / `base_top1_oracle_delta`
- `spearman_pred_base`: Spearman(pred, base_logit)

---

## Training Modes

### Phase 1 — SH Only (`TRAIN_SCORE_HEAD=True`, `JOINT_SCORE_FT=False`)

- ETPNav base policy fully frozen
- Only `ScoringHead` learns via KL ranking loss on oracle delta-nDTW
- Optimizer: Adam, `SH_LR=3e-5`, `SH_UPDATE_STEPS=1` updates per rollout step

### Phase 2 (J1) — Joint Fine-Tuning (`JOINT_SCORE_FT=True`)

**Freeze/Unfreeze:**
- Freeze: entire `self.policy` (image encoder, waypoint predictor stay frozen)
- Unfreeze: all of `vln_bert` + `scoring_head`

**Learning rate:** unified `JOINT_LR=1e-5` for all unfrozen modules

**Loss:**
```
L_total = L_nav + SCORE_ALPHA * L_sh
```
- `L_nav`: DAgger imitation loss (cross-entropy on action logits)
- `L_sh`: KL ranking loss over top-k ghosts, oracle delta-nDTW targets
- Config keys: `SCORE_ALPHA=1.0`

**Optimizer:** AdamW, unified `JOINT_LR=1e-5` for all modules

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
- **Normalization:** robust z-score only (no tanh).
- **Scale:** `etp_std` puts bonus in the same range as logit differences.
- If all deltas are identical (MAD < 1e-6), bonus = 0 for all.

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
Falls back to horizon=1 path if step1 preview fails.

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

## Config Reference (`MODEL.WM.*`)

All keys are in `vlnce_baselines/config/default.py`. Pass as CLI args: `MODEL.WM.KEY value`.

### Master switches

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.ENABLE` | `False` | Must be `True` to activate any WM/SH feature |
| `MODEL.WM.EVAL_ENABLE_RERANK` | `False` | Apply logit bonus at eval time |

### Eval / Reranker

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.SCORE_MODE` | `sh_score` | `sh_score` (learned) or `oracle_ndtw` (upper-bound) |
| `MODEL.WM.LAMBDA_FUSION` | `0.25` | Bonus scale: `bonus = lambda * zscore(pred) * etp_std` |
| `MODEL.WM.RERANK_TOPK` | `4` | Top-k ghosts (by base logit) to rerank |

### ScoringHead architecture

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.SH_ETP_DIM` | `768` | ghost_etp dimension (ETPNav cross-modal embedding) |
| `MODEL.WM.SH_EXTRA_FEAT_DIM` | `7` | pos_fts dimension (distance, direction, etc.) |
| `MODEL.WM.SH_HIDDEN_DIM` | `256` | MLP hidden dimension |
| `MODEL.WM.SH_DROPOUT` | `0.1` | Dropout in MLP |

### Phase 1 training (SH only)

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.TRAIN_SCORE_HEAD` | `False` | Enable Phase 1 SH training; base policy frozen |
| `MODEL.WM.TRAIN_SCORE_TOPK` | `4` | Top-k ghosts per step for KL loss |
| `MODEL.WM.SH_LR` | `3e-5` | SH Adam optimizer LR |
| `MODEL.WM.SH_T_TARGET` | `1.0` | Temperature for oracle delta softmax target |
| `MODEL.WM.SH_T_PRED` | `1.0` | Temperature for pred log_softmax |

### Joint fine-tuning (J1)

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.JOINT_SCORE_FT` | `False` | Enable J1: vln_bert + SH trained jointly |
| `MODEL.WM.SCORE_ALPHA` | `1.0` | SH loss weight: `L = L_nav + SCORE_ALPHA * L_sh` |
| `MODEL.WM.JOINT_LR` | `1e-5` | AdamW LR for all unfrozen modules |

### Oracle nDTW reranker only

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL.WM.ROOT_TOPK` | `8` | Top-k ghosts for oracle root expansion |
| `MODEL.WM.HORIZON` | `1` | `1`=coordinate-only, `2`=step1 preview + step2 coord |


---

## Key Files

| File | Role |
|------|------|
| `vlnce_baselines/models/etp/scoring_head.py` | ScoringHead module + KL ranking loss |
| `vlnce_baselines/models/etp/scoring_reranker.py` | Eval-time reranker (sh_score + oracle_ndtw) + diagnose_sh |
| `vlnce_baselines/ss_trainer_ETP_R1.py` | Training loop (Phase 1 + J1), target collection |
| `vlnce_baselines/config/default.py` | All config defaults (`MODEL.WM.*`) |
| `run_train_J1.sh` | J1 training launch script |
| `run_eval_J1.sh` | J1 eval with lambda sweep + SH diagnostics |
