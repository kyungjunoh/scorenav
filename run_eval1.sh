#!/bin/bash

#SBATCH --job-name=etpr1_ndtw_train
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=50G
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

CKPT_DIR=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_r2r_dagger

# ─────────────────────────────────────────────────────────────────────────────
# SH v7 early/mid-ckpt sweep
#   World-model feature is active.
#   Train metrics currently look strongest around iter30/50/60/80.
#   Start with the safer fusion range first: lambda 0.02, 0.05.
# ─────────────────────────────────────────────────────────────────────────────
for CKPT in 220; do
    for LAMBDA in 0.02 0.05 0.5; do
        LAMBDA_STR=$(echo $LAMBDA | tr '.' '_')
        echo ""
        echo "============================================================"
        echo "  [SH v7] iter${CKPT}  LAMBDA=${LAMBDA}  |  $(date)"
        echo "============================================================"
        bash run_r2r/main_server.bash eval 2441 \
            EVAL.CKPT_PATH_DIR ${CKPT_DIR}/ckpt.iter${CKPT}.pth \
            MODEL.WM.LAMBDA_FUSION ${LAMBDA} \
            RESULTS_DIR log/step1_wm/sh_v7_iter${CKPT}_lam${LAMBDA_STR}
    done
done

echo ""
echo "Job Finished at $(date)"
