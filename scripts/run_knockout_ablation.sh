#!/bin/bash
#SBATCH --job-name=etpr1_knockout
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

# ── Shared hyperparameters (same for every knockout run) ─────────────────────
EPOCHS=30
BATCH=64
LR=1e-4
HIDDEN=256
DROPOUT=0.1
W_FAIL=1.0
W_PAIR_S=0.3
W_PAIR_W=0.1
SEED=42

# ── Run all feature modes ─────────────────────────────────────────────────────
# geo_base_only is intentionally identical to no_visual — included for clarity.
for FEATURE_MODE in full no_step2 no_visual geo_base_only visual_only no_base; do

    OUTPUT_DIR=data/safety_module/knockout_${FEATURE_MODE}
    echo ""
    echo "========================================================"
    echo "  feature_mode: $FEATURE_MODE"
    echo "  output:       $OUTPUT_DIR"
    echo "========================================================"

    python scripts/train_safety_module.py \
        --oracle_dir      "$ORACLE_DIR" \
        --output_dir      "$OUTPUT_DIR" \
        --topk            $TOPK \
        --feature_mode    "$FEATURE_MODE" \
        --ablation        full \
        --epochs          $EPOCHS \
        --batch_size      $BATCH \
        --lr              $LR \
        --weight_decay    1e-4 \
        --warmup_steps    100 \
        --hidden_dim      $HIDDEN \
        --dropout         $DROPOUT \
        --w_fail          $W_FAIL \
        --w_pair_strong   $W_PAIR_S \
        --w_pair_weak     $W_PAIR_W \
        --fail_pos_weight 0.0 \
        --val_split       0.2 \
        --seed            $SEED \
        --device          cuda \
        --fp16 \
        --log_every       20 \
        --save_every      0 \
        --entropy_threshold   1.0 \
        --margin_threshold    0.5 \
        --fail_prob_threshold 0.7 \
        --lambda_fail         0.5 \
        --lambda_pair         0.1

    echo "  done at $(date)"
done

echo ""
echo "All knockout runs finished at $(date)"
echo ""

# ── Print summary table ───────────────────────────────────────────────────────
python scripts/summarize_knockout.py data/safety_module

echo "Job finished at $(date)"
