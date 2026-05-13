#!/bin/bash

# J1_score_joint_partial_unfreeze_stage2_only
#
# 목표: score head를 base policy와 joint fine-tuning
#   - Freeze: image encoder (rgb/depth), waypoint predictor
#   - Unfreeze: score_head, action_head (global_sap_head),
#               gmap embeddings, top-2 CrossmodalEncoder layers,
#               graph cross-attention
#   - Loss: L_total = L_nav + SCORE_ALPHA * L_score_rank + KL_BETA * L_KL
#   - KL_BETA decay: set to 0 after convergence by editing config
#
# 비교 대상:
#   A_base_only            — 순수 base policy (SH 없음)
#   S_freeze_score_head    — SH만 별도 학습 (base frozen)
#   J1 (this)              — joint fine-tuning (gradient 끊기지 않음)
#
# 핵심 질문: frozen base + post-hoc logit intervention이 문제였는지 확인

#SBATCH --job-name=etpr1_J1_joint_ft
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --mem=59G
#SBATCH --time=14-0
#SBATCH -o ./log/%x_%j.out
#SBATCH -e ./log/%x_%j.err

cd /data/kyungjun/VLN/ETP-R1

source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate hnrvln

export HABITAT_SIM_HEADLESS=1
export HABITAT_SIM_USE_EGL=1
export EGL_PLATFORM=surfaceless
unset DISPLAY

export MAGNUM_LOG=quiet
export GLOG_minloglevel=2
export HABITAT_SIM_LOG=error

export LD_LIBRARY_PATH="/home/kyungjun/anaconda3/envs/hnrvln/lib/python3.6/site-packages/habitat_sim-0.1.7-py3.6-linux-x86_64.egg/habitat_sim/_ext:${LD_LIBRARY_PATH:-}"

echo "Job Started at $(date)"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"

# ── Checkpoint to start from ─────────────────────────────────────────────────
# Use a well-trained base or SH-stage checkpoint.
# If starting from SH phase checkpoint (sh_state_dict present), the SH weights
# will be loaded automatically via _initialize_policy().
BASE_CKPT=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth

python -m torch.distributed.launch --nproc_per_node=4 --master_port 2452 run.py \
    --exp_name J1_score_joint_partial_unfreeze_stage2_only \
    --run-type dagger \
    --exp-config run_r2r/iter_train.yaml \
    SIMULATOR_GPU_IDS [0,1,2,3] \
    TORCH_GPU_IDS [0,1,2,3] \
    GPU_NUMBERS 4 \
    NUM_ENVIRONMENTS 4 \
    IL.iters 30000 \
    IL.lr 1e-5 \
    IL.log_every 50 \
    IL.ml_weight 1.0 \
    IL.sample_ratio 0.75 \
    IL.decay_interval 4000 \
    IL.load_from_ckpt True \
    IL.ckpt_to_load ${BASE_CKPT} \
    IL.is_requeue False \
    IL.waypoint_aug True \
    TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True \
    MODEL.pretrained_path pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt \
    \
    MODEL.WM.ENABLE True \
    MODEL.WM.EVAL_ENABLE_RERANK False \
    MODEL.WM.TRAIN_SCORE_HEAD True \
    MODEL.WM.SCORE_MODE sh_score \
    \
    MODEL.WM.JOINT_SCORE_FT True \
    MODEL.WM.SCORE_ALPHA 1.0 \
    \
    MODEL.WM.JOINT_LR 1e-5

echo "Job Finished at $(date)"
