#!/bin/bash

# rm data/*.log
mkdir -p data

response=$(sbatch worker12.sh)
echo "$response"

job_id=$(echo "$response" | awk '{print $NF}')
log_file="data/output_${job_id}.log"

echo "Aguardando o inicio do job e a criacao do log..."

while [ ! -f "$log_file" ]; do
    sleep 1
done

squeue -u $USER
echo "Reminder to use:"
echo "tail -f ${log_file}"

