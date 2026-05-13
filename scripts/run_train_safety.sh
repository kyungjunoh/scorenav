#!/bin/bash
#SBATCH --job-name=etpr1_safety
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-0
#SBATCH -o ./log/%x_%j.out
#SBATCH -e ./log/%x_%j.err

cd /data/kyungjun/VLN/ETP-R1

source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate hnrvln

echo "Job started at $(date)  SLURM_JOB_ID=$SLURM_JOB_ID"

# ── Dataset ──────────────────────────────────────────────────────────────────
ORACLE_DIR=data/oracle_dataset/val_unseen_k6_n100
TOPK=6

# ── Ablation: choose one ─────────────────────────────────────────────────────
#   full       — C: fail + pair    (default)
#   fail_only  — A: fail BCE only
#   pair_only  — B: ranking only
#   gated      — D: full + gating stats
ABLATION=full

OUTPUT_DIR=data/safety_module/${ABLATION}_v1

echo "Ablation: $ABLATION"
echo "Oracle:   $ORACLE_DIR"
echo "Output:   $OUTPUT_DIR"

python scripts/train_safety_module.py \
    --oracle_dir      "$ORACLE_DIR" \
    --output_dir      "$OUTPUT_DIR" \
    --topk            $TOPK \
    --ablation        $ABLATION \
    --epochs          30 \
    --batch_size      64 \
    --lr              1e-4 \
    --weight_decay    1e-4 \
    --warmup_steps    100 \
    --hidden_dim      256 \
    --dropout         0.1 \
    --w_fail          1.0 \
    --w_pair_strong   0.3 \
    --w_pair_weak     0.1 \
    --fail_pos_weight 0.0 \
    --val_split       0.2 \
    --seed            42 \
    --device          cuda \
    --log_every       20 \
    --save_every      10 \
    --entropy_threshold   1.0 \
    --margin_threshold    0.5 \
    --fail_prob_threshold 0.7 \
    --lambda_fail         0.5 \
    --lambda_pair         0.1

echo "Job finished at $(date)"
