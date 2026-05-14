#!/bin/bash

# Eval script for J1_score_joint_partial_unfreeze_stage2_only.
#
# Evaluates a J1 checkpoint with sh_score reranking enabled at eval time.
# Lambda sweep: set LAMBDA_FUSION to 0.0 (base only), 0.1, 0.25, 0.5.
# Set J1_CKPT to the checkpoint to evaluate.

#SBATCH --job-name=etpr1_J1_eval
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=45
#SBATCH --mem=50G
#SBATCH --time=3-0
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

CKPT_DIR=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/SH_freeze_base_kl_ranking

# ── Eval sweep over lambda_fusion ─────────────────────────────────────────────
for CKPT in 400 450 500 550 600 650; do
    echo "=== Evaluating checkpoint: ${CKPT} ==="
    for LAMBDA in 0.005 0.01 0.02 0.03 0.04 0.05; do
        echo "=== LAMBDA_FUSION=${LAMBDA} ==="
        python -m torch.distributed.launch --nproc_per_node=3 --master_port 2564 run.py \
            --exp_name SH_freeze_eval_lambda${LAMBDA} \
            --run-type eval \
            --exp-config run_r2r/iter_train.yaml \
            SIMULATOR_GPU_IDS [0,1,2] \
            TORCH_GPU_IDS [0,1,2] \
            GPU_NUMBERS 3 \
            NUM_ENVIRONMENTS 8 \
            IL.load_from_ckpt True \
            IL.ckpt_to_load ${CKPT_DIR}/ckpt.iter${CKPT}.pth \
            EVAL.CKPT_PATH_DIR ${CKPT_DIR}/ckpt.iter${CKPT}.pth \
            EVAL.SPLIT val_unseen \
            EVAL.SAVE_RESULTS True \
            IL.back_algo control \
            MODEL.WM.ENABLE True \
            MODEL.WM.EVAL_ENABLE_RERANK True \
            MODEL.WM.SCORE_MODE sh_score \
            MODEL.WM.LAMBDA_FUSION ${LAMBDA} \
            MODEL.WM.TRAIN_SCORE_HEAD True \
            MODEL.WM.SH_EXTRA_FEAT_DIM 7 \
            MODEL.pretrained_path pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt
    done
done


echo "Job Finished at $(date)"
