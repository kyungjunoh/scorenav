#!/bin/bash
#SBATCH --job-name=etpr1_oracle_ndtw
#SBATCH --nodes=1
#SBATCH -w vgi1
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=50G
#SBATCH --time=2-0
#SBATCH -o ./log/%x_%j.out
#SBATCH -e ./log/%x_%j.err

# Oracle upper-bound eval: rerank top-4 ghosts by actual step1 delta-nDTW.
# No learned model — uses gt_path to compute oracle bonus per candidate.
# Expected: SR should increase vs base; SPL/nDTW may decrease (longer paths).
#
# Run:
#   sbatch run_eval_oracle_ndtw.sh
#   bash   run_eval_oracle_ndtw.sh   (local)

cd /data/kyungjun/VLN/ETP-R1

source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate hnrvln

export HABITAT_SIM_HEADLESS=1
export HABITAT_SIM_USE_EGL=1
export EGL_PLATFORM=surfaceless
unset DISPLAY

export LD_LIBRARY_PATH="/home/kyungjun/anaconda3/envs/hnrvln/lib/python3.6/site-packages/habitat_sim-0.1.7-py3.6-linux-x86_64.egg/habitat_sim/_ext:${LD_LIBRARY_PATH:-}"

echo "Job started at $(date)  SLURM_JOB_ID=${SLURM_JOB_ID:-local}"

bash run_r2r/main_server.bash oracle_ndtw 2449

echo "Job finished at $(date)"
