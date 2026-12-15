#!/bin/bash
#SBATCH --job-name=wave_gpu_job
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=data/output_%j.log

mkdir -p data

echo "#############################################################"
echo "EXECUTING WORKER FOR JOB13 (GPU OFFLOADING)"
echo "#############################################################"
echo "[i] Rodando no: $(hostname)"
echo "[i] GPU Alocada: $CUDA_VISIBLE_DEVICES"

module load compilers/nvidia/nvhpc/24.11
nvc -O3 -mp=gpu job13.c -o job13 -lm

if [ $? -ne 0 ]; then
    echo "Erro na compilação com offloading!"
    exit 1
fi

./job13

echo ""
echo "Todos os experimentos de GPU foram concluídos com sucesso!"