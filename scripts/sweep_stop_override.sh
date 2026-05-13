#!/bin/bash
#SBATCH --job-name=etpr1_stop_sweep
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20G
#SBATCH --time=3-0
#SBATCH -o ./log/%x_%j.out
#SBATCH -e ./log/%x_%j.err

# ── Sweep G_stop_override_only over threshold grid ────────────────────────────
#
# Goal: find tau_stop_high / tau_stop_margin / tau_safe / tau_entropy that
#   maximises SR with minimal SPL / nDTW degradation and low harmful_rate.
#
# Usage:
#   sbatch scripts/sweep_stop_override.sh
#   OR:
#   bash scripts/sweep_stop_override.sh   (local run, slower)
#
# After sweep, compare each G run against the same-N A_base_only run:
#   python scripts/compare_stop_override.py \
#       --base_dir    data/eval_safety/val_unseen_A_base_only_n200 \
#       --override_dir data/eval_safety/val_unseen_G_stop_override_only_n200_<config_id> \
#       --output      data/eval_safety/paired_A_vs_G_<config_id>

cd /data/kyungjun/VLN/ETP-R1

source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate hnrvln

export HABITAT_SIM_HEADLESS=1
export HABITAT_SIM_USE_EGL=1
export EGL_PLATFORM=surfaceless
unset DISPLAY
export LD_LIBRARY_PATH="/home/kyungjun/anaconda3/envs/hnrvln/lib/python3.6/site-packages/habitat_sim-0.1.7-py3.6-linux-x86_64.egg/habitat_sim/_ext:${LD_LIBRARY_PATH:-}"

echo "Sweep started at $(date)  SLURM_JOB_ID=${SLURM_JOB_ID:-local}"

# ── Fixed parameters ──────────────────────────────────────────────────────────
CKPT=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth
PRETRAINED=/data/kyungjun/VLN/ETP-R1/pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt
SM_CKPT=data/safety_module/knockout_no_step2/best.pth
SPLIT=val_unseen
GPU=0
N=200    # episodes per config — increase to 500+ for final ablation

# Paired base run (run A once; G configs all compare against it)
BASE_OUT=data/eval_safety/${SPLIT}_A_base_only_n${N}

if [ ! -f "${BASE_OUT}/summary.json" ]; then
    echo "=== Running A_base_only (n=$N) ==="
    python scripts/eval_with_safety.py \
        --exp_config  run_r2r/iter_train.yaml \
        --base_ckpt   $CKPT \
        --pretrained  $PRETRAINED \
        --eval_mode   A_base_only \
        --split       $SPLIT \
        --output      $BASE_OUT \
        --gpu         $GPU \
        --max_episodes $N
else
    echo "=== A_base_only already done, skipping ==="
fi

# ── Threshold grid ────────────────────────────────────────────────────────────
TAU_STOP_HIGH_LIST=(0.75 0.85 0.90)
TAU_STOP_MARGIN_LIST=(0.5 1.0 1.5)
TAU_SAFE_LIST=(0.5 0.7 0.9)
TAU_ENTROPY_LIST=(0.8 1.0 1.2)

SWEEP_LOG=data/eval_safety/sweep_G_n${N}_summary.tsv

# Header
printf "config_id\ttau_stop_high\ttau_stop_margin\ttau_safe\ttau_entropy\t"
printf "SR\tSPL\tnDTW\tstop_override_rate\tflip_rate\t"
printf "helpful_rate\tharmful_rate\tnet_helpful\n" > $SWEEP_LOG

run_config() {
    local TSH=$1 TSM=$2 TS=$3 TE=$4
    local CFG_ID="tsh${TSH}_tsm${TSM}_ts${TS}_te${TE}"
    local OUT=data/eval_safety/${SPLIT}_G_stop_override_only_n${N}_${CFG_ID}
    local PAIRED=data/eval_safety/paired_A_vs_G_n${N}_${CFG_ID}

    echo ""
    echo "=== G config: $CFG_ID ==="
    echo "    tau_stop_high=$TSH  tau_stop_margin=$TSM  tau_safe=$TS  tau_entropy=$TE"

    if [ ! -f "${OUT}/summary.json" ]; then
        python scripts/eval_with_safety.py \
            --exp_config    run_r2r/iter_train.yaml \
            --base_ckpt     $CKPT \
            --pretrained    $PRETRAINED \
            --sm_ckpt       $SM_CKPT \
            --feature_mode  no_step2 \
            --eval_mode     G_stop_override_only \
            --split         $SPLIT \
            --output        $OUT \
            --gpu           $GPU \
            --max_episodes  $N \
            --tau_stop_high   $TSH \
            --tau_stop_margin $TSM \
            --tau_safe        $TS \
            --tau_entropy     $TE
    else
        echo "    [skip] already done"
    fi

    # Paired analysis
    if [ -f "${OUT}/summary.json" ] && [ ! -f "${PAIRED}/paired_summary.json" ]; then
        python scripts/compare_stop_override.py \
            --base_dir     $BASE_OUT \
            --override_dir $OUT \
            --output       $PAIRED \
            --delta_spl_margin 0.05
    fi

    # Extract to TSV
    if [ -f "${OUT}/summary.json" ] && [ -f "${PAIRED}/paired_summary.json" ]; then
        SR=$(python -c "import json; d=json.load(open('${OUT}/summary.json')); print(round(d['sr'],4))")
        SPL=$(python -c "import json; d=json.load(open('${OUT}/summary.json')); print(round(d['spl'],4))")
        NDTW=$(python -c "import json; d=json.load(open('${OUT}/summary.json')); print(round(d['ndtw'],4))")
        SOR=$(python -c "import json; d=json.load(open('${OUT}/summary.json')); print(round(d.get('stop_override_rate',0),4))")
        FR=$(python -c "import json; d=json.load(open('${OUT}/summary.json')); print(round(d.get('flip_rate',0),4))")
        HELP=$(python -c "import json; d=json.load(open('${PAIRED}/paired_summary.json')); print(round(d['helpful_rate'],4))")
        HARM=$(python -c "import json; d=json.load(open('${PAIRED}/paired_summary.json')); print(round(d['harmful_rate'],4))")
        NET=$(python -c "import json; d=json.load(open('${PAIRED}/paired_summary.json')); print(round(d['net_helpful_rate'],4))")
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$CFG_ID" "$TSH" "$TSM" "$TS" "$TE" \
            "$SR" "$SPL" "$NDTW" "$SOR" "$FR" \
            "$HELP" "$HARM" "$NET" >> $SWEEP_LOG
    fi
}

# ── Run grid ──────────────────────────────────────────────────────────────────
# Full 3×3×3×3 = 81 configs is too many. Run a focused subset first:
#   Fix tau_stop_margin=1.0, tau_entropy=1.0, sweep the two most important dims.
for TSH in "${TAU_STOP_HIGH_LIST[@]}"; do
    for TS in "${TAU_SAFE_LIST[@]}"; do
        run_config "$TSH" "1.0" "$TS" "1.0"
    done
done

# Then sweep tau_stop_margin with best TSH/TS (update after inspecting TSV):
# for TSM in "${TAU_STOP_MARGIN_LIST[@]}"; do
#     run_config "0.85" "$TSM" "0.7" "1.0"
# done

echo ""
echo "=== Sweep done at $(date) ==="
echo "Results in: $SWEEP_LOG"
echo ""
echo "Top configs by SR:"
sort -t$'\t' -k6 -rn $SWEEP_LOG | head -5
echo ""
echo "Top configs by net_helpful_rate:"
sort -t$'\t' -k13 -rn $SWEEP_LOG | head -5
