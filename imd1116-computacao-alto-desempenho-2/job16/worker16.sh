#!/bin/bash
#SBATCH --job-name=job16-vector-sum
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=data/job16_%j.log

set -euo pipefail

mkdir -p data

echo "============================================================"
echo "JOB16 - CUDA VECTOR SUM"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "GPU allocation:"
nvidia-smi
echo "============================================================"

module load compilers/nvidia/nvhpc/24.11

echo "[compile] nvcc version:"
nvcc --version

echo "[compile] Building job16.cu..."
nvcc -O3 -std=c++17 job16.cu -o job16

echo "[run] Starting vector-size and block-size experiments..."
./job16

echo "[done] Results: data/job16_results.csv"
