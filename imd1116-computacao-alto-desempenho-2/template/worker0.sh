#!/bin/bash
#SBATCH --job-name=wave_cuda_job
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:03:00
#SBATCH --output=data/output_%j.log

mkdir -p data

echo "#############################################################"
echo "EXECUTING WORKER FOR JOB14 (CUDA WAVE SIMULATION)"
echo "#############################################################"
echo "[i] Rodando no: $(hostname)"
echo "[i] GPU Alocada: $CUDA_VISIBLE_DEVICES"

module load compilers/nvidia/nvhpc/24.11

if ! command -v nvcc &> /dev/null; then
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
fi

nvcc --version

nvcc -O3 job14.cu -o job14 -lm

if [ $? -ne 0 ]; then
    echo "Erro na compilação do código CUDA!"
    exit 1
fi

echo "--- EXPERIMENTO 1: Malha Pequena (500 x 500, NT=1000) ---"
./job14 500 500 1000

echo "--- EXPERIMENTO 2: Malha Media (1000 x 1000, NT=5000) ---"
./job14 1000 1000 5000

echo "--- EXPERIMENTO 3: Malha Grande (2000 x 1000, NT=5000 - Padrao) ---"
./job14 2000 1000 5000

echo "--- EXPERIMENTO 4: Malha Muito Grande (4000 x 2000, NT=5000) ---"
./job14 4000 2000 5000

echo ""
echo "Todos os experimentos de GPU (CUDA) foram concluidos com sucesso!"