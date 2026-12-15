#!/bin/bash
#SBATCH --job-name=job19
#SBATCH --partition=amd-512
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=data/output_%j.log

set -euo pipefail

mkdir -p data

echo "============================================================"
echo "JOB19 - MPI MATRIX-VECTOR MULTIPLICATION"
echo "============================================================"
echo "[i] Host: $(hostname)"
echo "[i] Nodes requested: 2"
echo "[i] Maximum MPI tasks: 8"
echo "[i] MPI compiler: $(which mpicc)"
mpicc --version | head -n 1

mpicc -O3 -std=c11 -Wall -Wextra job19.c -lm -o job19

echo
echo "[i] Linked MPI libraries:"
ldd ./job19 | grep -E 'libmpi|open-rte|open-pal' || true

RESULTS="data/job19_results.csv"
echo "M,N,processes,nodes,serial_s,parallel_s,speedup,efficiency,max_error" > "$RESULTS"

# All tested M values are divisible by 2, 4 and 8, allowing MPI_Scatter
# and MPI_Gather with equal-sized blocks.
for p in 2 4 8; do
    tasks_per_node=$((p / 2))

    for n in 512 1024 2048 4096; do
        echo
        echo "[i] Matrix: ${n}x${n} | MPI tasks: ${p} | nodes: 2"

        srun --nodes=2 \
             --ntasks="$p" \
             --ntasks-per-node="$tasks_per_node" \
             --distribution=block:block \
             --cpu-bind=none \
             --kill-on-bad-exit=1 \
             ./job19 "$n" "$n" 3 \
             | tee -a "$RESULTS"
    done
done

echo
echo "[i] Results saved to $RESULTS"
echo "[i] All Job19 experiments completed."
