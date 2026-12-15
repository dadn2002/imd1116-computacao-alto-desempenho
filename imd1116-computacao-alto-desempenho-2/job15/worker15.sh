#!/bin/bash
#SBATCH --job-name=blur_cuda_npp
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=data/output_%j.log

set -euo pipefail
mkdir -p data

IMAGE="${1:-data/input.jpg}"
if [[ ! -f "$IMAGE" ]]; then
    echo "ERRO: imagem nao encontrada: $IMAGE"
    echo "Copie uma imagem para data/input.jpg ou envie o caminho como argumento."
    exit 2
fi

echo "============================================================"
echo "BLUR CUDA + NPP"
echo "[i] Host: $(hostname)"
echo "[i] GPU: ${CUDA_VISIBLE_DEVICES:-nao informada}"
echo "[i] Imagem: $IMAGE"
echo "============================================================"

module load compilers/nvidia/nvhpc/24.11
if ! command -v nvcc >/dev/null 2>&1; then
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
fi

nvcc --version
nvcc -O3 -std=c++14 job15.cu -o job15 \
    -lnppif -lnppc -lm

echo "width,height,block_x,block_y,seq_s,cuda_kernel_s,cuda_total_s,npp_filter_s,npp_total_s" \
    | tee data/results_${SLURM_JOB_ID}.csv

for cfg in "8 8" "16 16" "32 8" "32 16"; do
    read -r BX BY <<< "$cfg"
    echo
    echo "--- Bloco ${BX}x${BY} ---"
    output=$(./job15 "$IMAGE" "data/blur_${BX}x${BY}" "$BX" "$BY")
    printf '%s\\n' "$output" | tee -a "data/results_${SLURM_JOB_ID}.txt"
    csv_line=$(printf '%s\\n' "$output" | sed -n 's/^CSV: //p')
    if [[ -n "$csv_line" ]]; then
        echo "$csv_line" >> "data/results_${SLURM_JOB_ID}.csv"
    fi
done

echo
echo "Execucao concluida. Resultados em data/results_${SLURM_JOB_ID}.txt"
