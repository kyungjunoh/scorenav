#!/bin/bash

#SBATCH --job-name=etpr1_ndtw_train
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=40G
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

export LD_LIBRARY_PATH="/home/kyungjun/anaconda3/envs/hnrvln/lib/python3.6/site-packages/habitat_sim-0.1.7-py3.6-linux-x86_64.egg/habitat_sim/_ext:${LD_LIBRARY_PATH:-}"

echo "Job Started at $(date)"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"

CKPT_DIR=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_rxr_dagger/move

# ─────────────────────────────────────────────────────────────────────────────
# [B] SH eval — store/iter990 (step1_ctx 160 iter 학습됨, scale fix 적용)
#   iter450: step1_proj random init → 노이즈 심함 → skip
# ─────────────────────────────────────────────────────────────────────────────
for LAMBDA in 0.02 0.05 0.1 0.2; do
    LAMBDA_STR=$(echo $LAMBDA | tr '.' '_')
    echo ""
    echo "============================================================"
    echo "  [SH scaled] store/iter990  LAMBDA=${LAMBDA}  |  $(date)"
    echo "============================================================"
    bash run_rxr/main_server.bash eval 2441 \
        EVAL.CKPT_PATH_DIR ${CKPT_DIR}/ckpt.iter990.pth \
        MODEL.WM.LAMBDA_FUSION ${LAMBDA} \
        RESULTS_DIR log/step1_rxr/sh_v5_iter990_lam${LAMBDA_STR}
done

echo ""
echo "Job Finished at $(date)"
