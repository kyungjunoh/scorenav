#!/bin/bash
#SBATCH --job-name=etpr1_oracle_extract
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=15G
#SBATCH --time=2-0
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

echo "Job started at $(date)  SLURM_JOB_ID=$SLURM_JOB_ID"

# ── Set checkpoint to evaluate ───────────────────────────────────────────────
CKPT=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth
PRETRAINED=/data/kyungjun/VLN/ETP-R1/pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt
SPLIT=val_unseen
MAX_EPS=800     # small sanity extraction — raise to 2000+ for full split
TOPK=6
GPU=0

OUTPUT=data/oracle_dataset/${SPLIT}_k${TOPK}_n${MAX_EPS}

echo "Extracting oracle dataset:"
echo "  ckpt:   $CKPT"
echo "  pretrain: $PRETRAINED"
echo "  split:  $SPLIT"
echo "  max_ep: $MAX_EPS"
echo "  topk:   $TOPK"
echo "  output: $OUTPUT"

python scripts/preextract_oracle_dataset.py \
    --config run_r2r/iter_train.yaml \
    --ckpt "$CKPT" \
    --pretrained_path "$PRETRAINED" \
    --output "$OUTPUT" \
    --split "$SPLIT" \
    --max_episodes "$MAX_EPS" \
    --topk "$TOPK" \
    --gpu "$GPU" \
    --step2_best

echo "Job finished at $(date)"
