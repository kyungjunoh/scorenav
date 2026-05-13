#!/bin/bash
#SBATCH --job-name=etpr1_safety_eval
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20G
#SBATCH --time=1-0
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

# ── Base policy checkpoint ────────────────────────────────────────────────────
CKPT=/data/kyungjun/VLN/ETP-R1/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth
PRETRAINED=/data/kyungjun/VLN/ETP-R1/pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt
SPLIT=val_unseen
GPU=0

# ── Safety module checkpoints ─────────────────────────────────────────────────
#   B_oracle   = trained with feature_mode=full
#   C_no_step2 = trained with feature_mode=no_step2
SM_CKPT_FULL=data/safety_module/knockout_full/best.pth
SM_CKPT_NSTEP2=data/safety_module/knockout_no_step2/best.pth

# ── Evaluation runs (same-subset comparisons) ────────────────────────────────
#   Run order:  A → G → C → B → F
#   A: cheapest (no SM, no previews)
#   G: cheap (step1 preview only at STOP steps, 1 candidate) — KEY ABLATION
#   C: no step2 previews
#   B/F: expensive (online step1+step2 for top-k candidates)
#
#   A_base_only          — no safety module, base policy only
#   G_stop_override_only — pure STOP calibration (paper core claim)
#   B_oracle             — full safety (oracle step2 features computed online)
#   C_no_step2           — safety without oracle future feature
#   D_fail_only          — fail BCE penalty only
#   E_fail_pair          — fail + pairwise ranking
#   F_full               — fail + pair + anti-loop penalty
EVAL_MODES=(A_base_only)

# Run paired, same-subset evals (shuffle disabled in eval_with_safety.py)
MAX_EPISODES_1=0
RUN_N100=0
MAX_EPISODES_2=100

# ── G_stop_override_only thresholds ───────────────────────────────────────────
TAU_STOP_HIGH=0.85
TAU_STOP_MARGIN=1.0
TAU_SAFE=0.7
TAU_ENTROPY=1.0

# ── Anti-loop parameters ──────────────────────────────────────────────────────
LAMBDA_VISIT=0.3
LAMBDA_BACKTRACK=0.7

# ── Safety intervention thresholds ────────────────────────────────────────────
ENTROPY_THRESH=1.0
MARGIN_THRESH=0.5
FAIL_PROB_THRESH=0.7
LAMBDA_FAIL=0.5
LAMBDA_PAIR=0.1

run_one() {
    EVAL_MODE=$1
    MAX_EPISODES=$2

    # ── Output ───────────────────────────────────────────────────────────────
    if [ "$MAX_EPISODES" -gt 0 ]; then
        OUTPUT=data/eval_safety/${SPLIT}_${EVAL_MODE}_n${MAX_EPISODES}
    else
        OUTPUT=data/eval_safety/${SPLIT}_${EVAL_MODE}
    fi

    echo "Eval mode:      $EVAL_MODE"
    echo "Split:          $SPLIT"
    echo "Output:         $OUTPUT"
    echo "Base ckpt:      $CKPT"

    case $EVAL_MODE in
        A_base_only)
            echo "Mode A: base policy only (no safety module, no previews)"
            python scripts/eval_with_safety.py \
                --exp_config    run_r2r/iter_train.yaml \
                --base_ckpt     $CKPT \
                --pretrained    $PRETRAINED \
                --eval_mode     A_base_only \
                --split         $SPLIT \
                --output        $OUTPUT \
                --gpu           $GPU \
                --max_episodes  $MAX_EPISODES
            ;;

        G_stop_override_only)
            echo "Mode G: pure STOP calibration (no ghost reranking)"
            echo "  tau_stop_high=$TAU_STOP_HIGH  tau_stop_margin=$TAU_STOP_MARGIN"
            echo "  tau_safe=$TAU_SAFE  tau_entropy=$TAU_ENTROPY"

            python scripts/eval_with_safety.py \
                --exp_config    run_r2r/iter_train.yaml \
                --base_ckpt     $CKPT \
                --pretrained    $PRETRAINED \
                --sm_ckpt       $SM_CKPT_NSTEP2 \
                --feature_mode  no_step2 \
                --eval_mode     G_stop_override_only \
                --split         $SPLIT \
                --output        $OUTPUT \
                --gpu           $GPU \
                --max_episodes  $MAX_EPISODES \
                --tau_stop_high   $TAU_STOP_HIGH \
                --tau_stop_margin $TAU_STOP_MARGIN \
                --tau_safe        $TAU_SAFE \
                --tau_entropy     $TAU_ENTROPY
            ;;

        B_oracle|C_no_step2)
            # Select correct checkpoint based on mode
            if [ "$EVAL_MODE" = "B_oracle" ]; then
                SM_CKPT=$SM_CKPT_FULL
                FEAT_MODE=full
            else
                SM_CKPT=$SM_CKPT_NSTEP2
                FEAT_MODE=no_step2
            fi
            echo "Mode $EVAL_MODE: safety module ckpt=$SM_CKPT  feature_mode=$FEAT_MODE"

            python scripts/eval_with_safety.py \
                --exp_config    run_r2r/iter_train.yaml \
                --base_ckpt     $CKPT \
                --pretrained    $PRETRAINED \
                --sm_ckpt       $SM_CKPT \
                --feature_mode  $FEAT_MODE \
                --eval_mode     $EVAL_MODE \
                --split         $SPLIT \
                --output        $OUTPUT \
                --gpu           $GPU \
                --max_episodes  $MAX_EPISODES \
                --entropy_threshold   $ENTROPY_THRESH \
                --margin_threshold    $MARGIN_THRESH \
                --fail_prob_threshold $FAIL_PROB_THRESH \
                --lambda_fail         $LAMBDA_FAIL \
                --lambda_pair         $LAMBDA_PAIR \
                --lambda_visit        $LAMBDA_VISIT \
                --lambda_backtrack    $LAMBDA_BACKTRACK
            ;;

        D_fail_only|E_fail_pair|F_full)
            echo "Mode $EVAL_MODE: safety module ckpt=$SM_CKPT_FULL  feature_mode=full"

            python scripts/eval_with_safety.py \
                --exp_config    run_r2r/iter_train.yaml \
                --base_ckpt     $CKPT \
                --pretrained    $PRETRAINED \
                --sm_ckpt       $SM_CKPT_FULL \
                --feature_mode  full \
                --eval_mode     $EVAL_MODE \
                --split         $SPLIT \
                --output        $OUTPUT \
                --gpu           $GPU \
                --max_episodes  $MAX_EPISODES \
                --entropy_threshold   $ENTROPY_THRESH \
                --margin_threshold    $MARGIN_THRESH \
                --fail_prob_threshold $FAIL_PROB_THRESH \
                --lambda_fail         $LAMBDA_FAIL \
                --lambda_pair         $LAMBDA_PAIR \
                --lambda_visit        $LAMBDA_VISIT \
                --lambda_backtrack    $LAMBDA_BACKTRACK
            ;;

        *)
            echo "Unknown EVAL_MODE: $EVAL_MODE"
            exit 1
            ;;
    esac
}

for EVAL_MODE in "${EVAL_MODES[@]}"; do
    run_one "$EVAL_MODE" "$MAX_EPISODES_1"
done

if [ "$RUN_N100" -eq 1 ]; then
    for EVAL_MODE in "${EVAL_MODES[@]}"; do
        run_one "$EVAL_MODE" "$MAX_EPISODES_2"
    done
fi

echo "Job finished at $(date)"
