# ETP-R1 Score Head Experiment Summary

## Goal

- Improve `val_unseen` by reranking ghost actions from the current position.
- Oracle using actual 1-step ghost preview showed a much larger gain than the learned score head.
- Target outcome is not `+0.x`, but something closer to `+2~3` absolute improvement.

## What We Tried

### 1. Basic score-head rerank

- Files:
  - `vlnce_baselines/models/etp/scoring_head.py`
  - `vlnce_baselines/models/etp/world_model_reranker.py`
  - `vlnce_baselines/ss_trainer_ETP_R1.py`
- Initial idea:
  - Predict ghost score from `ghost_etp + txt + visited_seq`
  - Add score bonus to base logits during eval
- Result:
  - Mostly similar to base
  - Small gains at low lambda, degradation at higher lambda

### 2. Eval-side calibration

- Added:
  - rerank only base top-k ghosts
  - confidence gate
  - adaptive lambda
  - bonus clipping
- Result:
  - More stable
  - Did not meaningfully change the ceiling

### 3. Training target realignment

- Switched from:
  - all-ghost geometry nDTW target
- To:
  - base top-k ghost candidates
  - actual 1-step preview
  - `delta_ndtw = ndtw_after - ndtw_current`
  - group softmax + `0.5 * top1 CE`
  - tie handling with `eps = 0.01`
- Result:
  - Training metrics improved clearly
  - First real eval gain appeared around `iter230`
  - Still only small absolute gain

### 4. Stronger action features

- Added to score head:
  - `gmap_pos_fts`
  - standardized base ghost logit
- Result:
  - Training still healthy
  - Did not yet show a clear “step-change” in expected gain

## Current Interpretation

- The problem was not only fusion.
- Fixing train/eval candidate mismatch helped.
- But current score-head still behaves mostly like a better local reranker, not a strong future-value estimator.
- If we want `+2~3`, we likely need stronger future-conditioned information.

### Why Previous 2-Step SH Failed

- We previously tried predicting a 2-step-style target with a score head that still only saw current-step inputs.
- That setup underperformed, but the likely failure mode was:
  - the target horizon became longer
  - the input information did not become richer enough to support that longer-horizon prediction
- In other words, the issue was probably not “2-step supervision is always bad”.
- A more accurate interpretation is:
  - `2-step target only` was too hard with `current-state-only` features
  - so the model could not infer meaningful future value
- This is why the next multi-step direction should not be a plain retry of old 2-step SH.
- Instead, it should be:
  - `1-step actual anchor`
  - plus `imagined step-2` feature/value
  - so the model gets extra future-conditioned evidence that matches the longer-horizon target.

## Next Direction

### World-model feature into score head

- Add world-model-predicted future visual feature as an additional conditioning input.
- Candidate design:
  - base top-k ghosts only
  - score head input:
    - `ghost_etp`
    - `txt`
    - `visited`
    - geometry/base-logit features
    - world-model predicted future pano feature
- Important:
  - This only makes sense if the world model is trained or loaded from a checkpoint with `wm_state_dict`.
  - If the world model is random, the feature is meaningless.

### Future Direction: Candidate-Conditioned Multi-Step World Model

- If 1-step world-model feature augmentation still gives only small gains, move to a stronger decision-time imagination setup.
- Core idea:
  - take `base top-k` ghost candidates
  - imagine short-horizon future rollout for each candidate
  - estimate candidate-specific future value
  - rerank actions using that value
- Preferred starting point:
  - short horizon (`H=2~4`)
  - candidate-conditioned rollout
  - instruction-aware future value
  - progress / `delta_ndtw` / best-future-score style objective
- This should be treated as a direct candidate valuation module, not just another generic feature source for the score head.

## Difference from DreamWalker / NavMorph

- We should avoid positioning this work as a generic world model for navigation.
- The target identity should be:
  - `candidate-conditioned`
  - `decision-time`
  - `instruction-conditioned`
  - `reranking/value-oriented`
- In other words:
  - DreamWalker / NavMorph style directions are closer to learning future representations or navigation dynamics in a broad sense.
  - Our direction should focus on fixing local branching errors by assigning future value to discrete ghost candidates at the current step.
- Practical distinction:
  - not “predict the future well” in the abstract
  - but “predict which current candidate leads to better future instruction-following progress”
- Stronger differentiators to preserve:
  - top-k ghost candidate conditioning
  - short-horizon imagined evaluation
  - direct action reranking objective
  - future progress / `delta_ndtw` supervision
  - optional hybrid setup where 1-step actual preview anchors later imagined rollout

## Practical Status

- Best learned signal so far:
  - `base top-k + actual 1-step preview delta_ndtw`
- Best observed eval behavior:
  - small but real gains around specific mid checkpoints
- Open question:
  - can world-model future visual features convert the reranker from `small correction` into `strong action selector`?

---

## v7 → v8 진행 상황 (2026-05-11)

### Bug fix: train/eval extra_feat logit_z mismatch

- **문제**: eval에서 top-k logits만으로 z-score 계산 → train(전체 ghost 기준)과 분포 불일치
- **수정**: `_score_head_extra_feats`에 `ref_logits` 파라미터 추가, eval에서 `ref_logits=g_logits` 전달
- **파일**: `vlnce_baselines/models/etp/world_model_reranker.py`

### v8: CandidateValueHead 구현 (wm_candidate_eval mode)

- **핵심 전환**: "world model as feature → SH" 에서 "world model as candidate evaluator → CVH" 로
- **파이프라인** (per top-k ghost 후보 g):
  1. actual step1 forward → `step1_ndtw`, `step1_pano_rgb`
  2. step1 greedy next ghost → `delta_to_step2`
  3. `WM(step1_pano, delta_to_step2)` → `pred_step2_pano` (imagined)
  4. `CVH(pred_step2_pano, txt)` → `future_val`
  5. `score = step1_ndtw + wm_value_w * future_val`
- **훈련 target**: `delta_ndtw = step2_ndtw - step1_ndtw` (absolute 대신 delta 사용)
  - 이유: step2 absolute nDTW는 trajectory 전체에 의존 → variance 너무 큼
  - delta는 "step1→step2 전환이 더 나은가"만 측정 → 더 stable
- **CVH 구조 (업데이트)**: 4-branch linear, no cross-attn
  ```
  step1_pano  (actual step1, mean-pooled) → step1_proj → H
  pred_pano   (WM-imagined step2, mean-pooled) → step2_proj → H
  txt_embeds  (masked mean-pooled) → txt_proj → H
  extra_feats (logit_z + pos_fts) → extra_proj → H//4
  concat [H, H, H, H//4] → MLP → scalar
  ```
  - `extra_feats` = logit z-score (1) + gmap_pos_fts (7) = 8 dims
    - logit_z: 해당 ghost의 base logit을 전체 ghost 대비 z-score
    - pos_fts: [sin/cos heading, sin/cos elevation, rel_dist, shortest_dist, shortest_step]
- **Loss**: pure ranking (rank_w=1.0, MSE 제거)
  - 이유: absolute value regression보다 ordinal preference가 정보론적으로 더 learnable
  - SH도 이미 group softmax (ranking)을 쓰고 있음 — 같은 방향

### v8 훈련 절차

1. v7 계속 실행 → `wm_vis_loss` 수렴 대기 (iter210: 0.151, ~0.13 목표)
2. 수렴 checkpoint를 `run_train_sh_v8.sh`의 `WM_CKPT`에 지정
3. v8 실행: `TRAIN_CVH=True`, `TRAIN_WM=False` (WM frozen)
   - 현재 job kill 후 재시작 필요 (gt_data bug + CVH feature 업데이트 반영)
4. `cvh_loss` 수렴 후 `run_eval_v8.sh` 실행

### 예상 병목

- WM 품질이 선행 조건: `wm_vis_loss` 수렴 안 되면 `pred_step2_pano`가 노이즈 → CVH 무의미
- `cvh_loss` 수렴 확인 필요 (ranking loss 기준 ~ 수렴 확인)
- eval sweep: `WM_VALUE_W` × `LAMBDA_FUSION` × checkpoint iter
