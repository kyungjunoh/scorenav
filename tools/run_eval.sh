#!/bin/bash

# --- Slurm 리소스 설정 ---
#SBATCH --job-name=test       # 작업 이름
#SBATCH --nodes=1                  # 노드 1개
#SBATCH -w vgi1                    # 대상 노드: vgi1 [cite: 1520]
#SBATCH -p batch                   # 파티션: sbatch는 batch 파티션 사용 권장 (최대 14일) [cite: 1306, 1314]
#SBATCH --gres=gpu:rtx_4090:2      # GPU: vgi1의 4090 1개 요청 (가이드에 따라 타입 명시) [cite: 1250, 1553]
#SBATCH --cpus-per-gpu=16           # GPU당 CPU 8개 (요청하신 사항) [cite: 1557]
#SBATCH --mem=30G                  # 메모리 15GB (요청하신 사항) [cite: 1558]
#SBATCH --time=14-0                # 최대 실행 시간 (일-시간) [cite: 1560]
#SBATCH -o ./logs/%x_%j.out        # 표준 출력 로그 저장 경로 (%x:job명, %j:jobID) [cite: 1561]
#SBATCH -e ./logs/%x_%j.err        # 에러 로그 저장 경로 [cite: 1562]

# --- 환경 설정 ---
# 1. 작업 경로로 이동
cd /data/kyungjun/VLN/ETP-R1/tools

# 2. Conda 초기화 및 가상환경 활성화
# (사용 중인 가상환경 이름이 있다면 'base' 대신 해당 이름을 적어주세요)
source /home/$USER/anaconda3/etc/profile.d/conda.sh
conda activate base  # <-- 여기에 가상환경 이름을 입력하세요 [cite: 1564]

# --- 실행 명령어 ---
# Slurm이 할당한 GPU를 0번으로 매핑해주므로 CUDA_VISIBLE_DEVICES=0 사용 가능 [cite: 1321]
echo "Job Started at $(date)"
export LD_LIBRARY_PATH=/home/kyungjun/anaconda3/lib:$LD_LIBRARY_PATH
python test.py
echo "Job Finished at $(date)"