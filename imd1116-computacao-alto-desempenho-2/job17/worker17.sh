#!/bin/bash
#SBATCH --job-name=mpi_benchmark
#SBATCH --partition=amd-512
#SBATCH --ntasks=2
#SBATCH --output=data/output_%j.log
#SBATCH --time=00:03:00


set -e
mkdir -p data

for mode in send bsend rsend ssend; do
    echo "Compiling mpi_${mode}.c"
    mpicc -O3 -Wall -Wextra "mpi_${mode}.c" -o "mpi_${mode}"
done

for mode in send bsend rsend ssend; do
    echo "Running mpi_${mode}"
    srun --ntasks=2 "./mpi_${mode}" > "data/${mode}.csv"
    echo "Finished mpi_${mode}"
done

echo "All MPI benchmarks completed."
