#!/bin/bash
#SBATCH --job-name=job18
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00
#SBATCH --output=data/output_%j.log

set -euo pipefail

mkdir -p data

echo "============================================================"
echo "JOB18 - MPI MASTER-WORKER / CUDA WAVE PROPAGATION"
echo "============================================================"

echo
echo "[i] Host: $(hostname)"
echo "[i] MPI tasks: 3 (1 master + 2 workers)"
echo "[i] GPU allocation: ${CUDA_VISIBLE_DEVICES:-unknown}"

# ------------------------------------------------------------
# System MPI environment (same MPI used by Job17)
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[i] System MPI environment"
echo "============================================================"

export PATH="/usr/bin:$PATH"

echo "[i] MPI C compiler:"
which mpicc
mpicc --version | head -n 1

echo
echo "[i] MPI C++ compiler:"
which mpicxx
mpicxx -show

# ------------------------------------------------------------
# Load NVHPC for CUDA compilation
# ------------------------------------------------------------

echo
echo "[i] Loading NVHPC..."

module load compilers/nvidia/nvhpc/24.11

# Suppress OpenMPI runtime warnings
export OMPI_MCA_btl="self,vader,tcp"
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_pml=ob1

echo
echo "[i] CUDA compiler:"
which nvcc
nvcc --version | tail -n 1

# ------------------------------------------------------------
# Compile CUDA + system MPI
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[i] Compiling job18.cu"
echo "============================================================"

nvcc -O3 -std=c++14 \
    -ccbin /usr/bin/g++ \
    -I/usr/include \
    -L/usr/lib64 \
    -Xlinker -rpath -Xlinker /usr/lib64 \
    job18.cu -lmpi -o job18

echo "[i] Compilation completed."

# ------------------------------------------------------------
# Inspect linked MPI libraries
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[i] MPI libraries linked to job18"
echo "============================================================"

ldd ./job18 | grep -E 'libmpi|open-rte|open-pal|pmix' || true

# ------------------------------------------------------------
# Execute master-worker scheduler
# ------------------------------------------------------------

echo
echo "============================================================"
echo "[i] Executing with 2 workers"
echo "============================================================"

srun --ntasks=3 \
    --cpu-bind=none \
    --kill-on-bad-exit=1 \
    ./job18 500 500 1000 \
    | tee data/job18_run.txt

echo
echo "[i] Execution completed."
echo "All Job18 tasks completed."

