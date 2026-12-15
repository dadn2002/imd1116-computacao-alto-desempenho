#!/bin/bash 
#SBATCH --job-name=OMP_hello 
#SBATCH --time=0-0:5
#SBATCH --cpus-per-task=8 

./hello_openmp