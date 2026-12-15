#!/bin/bash
set -euo pipefail

mkdir -p data
response=$(sbatch worker18.sh)
echo "$response"

job_id=$(echo "$response" | awk '{print $NF}')
log_file="data/output_${job_id}.log"

echo "Aguardando a criacao do log..."
while [ ! -f "$log_file" ]; do
    sleep 1
done

echo "Job enviado: $job_id"
squeue -u "$USER"
echo "Acompanhe com:"
echo "tail -f ${log_file}"
