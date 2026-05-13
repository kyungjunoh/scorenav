#!/bin/bash

# --- Slurm 리소스 설정 ---
#SBATCH --job-name=topdown
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:3
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=44G
#SBATCH --time=14-0
#SBATCH -o /data/kyungjun/VLN/ETP-R1/my_tools/logs/%x_%j.out
#SBATCH -e /data/kyungjun/VLN/ETP-R1/my_tools/logs/%x_%j.err

# --- 환경 설정 ---
source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate test

cd /data/kyungjun/VLN/ETP-R1/my_tools
mkdir -p logs

echo "===== Job Started at $(date) ====="
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')"
echo ""

# python test.py \
#     --video-dir /data/kyungjun/VLN/ETP-R1/data/logs/video/new/release_r2r_grpo_val_unseen \
#     --output-json /data/kyungjun/VLN/ETP-R1/my_tools/eval_results_new.json \
#     --model Qwen/Qwen3-VL-32B-Instruct-FP8 \
#     --num-frames 64

python /data/kyungjun/VLN/ETP-R1/my_tools/tool/topdown_path_score.py

echo ""
echo "===== Job Finished at $(date) ====="