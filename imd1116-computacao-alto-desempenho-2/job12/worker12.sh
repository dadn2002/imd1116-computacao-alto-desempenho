#!/bin/bash
#SBATCH --job-name=wave_openmp_job
#SBATCH --partition=intel-128
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=data/output_%j.log

mkdir -p data

echo "#############################################################"
echo "EXECUTING WORKER FOR JOB12"
echo "#############################################################"
echo "[i] Rodando no: $(hostname)"
echo "[i] Numero de CPUs alocadas: $SLURM_CPUS_PER_TASK"

gcc -O3 -fopenmp job12.c -o job12 -lm

if [ $? -ne 0 ]; then
    echo "Erro na compilação!"
    exit 1
fi

POLICIES=("false" "true" "close" "spread")

for policy in "${POLICIES[@]}"; do
    echo ""
    echo "#############################################################"
    echo "POLITICA DE AFINIDADE OMP_PROC_BIND = $policy"
    echo "#############################################################"
    
    export OMP_PROC_BIND=$policy
    export OMP_PLACES=cores
    
    ./job12
done

echo ""
echo "Todos os experimentos foram concluídos com sucesso!"


