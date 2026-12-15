# Job 19 - Multiplicacao de matriz por vetor com MPI

Implementacao usando somente MPI e operacoes nativas de C. Nao utiliza CUDA,
OpenMP ou bibliotecas numericas externas.

## Arquivos
- `job19.c`: programa MPI.
- `worker19.sh`: submissao Slurm usando dois nos e testando 2, 4 e 8 processos.
- `plot.py`: gera graficos de tempo, speedup e eficiencia.

## Compilar e executar manualmente
```bash
mpicc -O3 -std=c11 -Wall -Wextra job19.c -lm -o job19
srun --nodes=2 --ntasks=4 --ntasks-per-node=2 --cpu-bind=none ./job19 1024 1024 3
```

Argumentos: `M N [repeticoes]`. Para usar `MPI_Scatter` e `MPI_Gather`
com blocos iguais, M precisa ser divisivel pelo numero de processos.
O programa tambem exige `M*N <= INT_MAX`, pois os contadores MPI usados
por `MPI_Scatter` e `MPI_Gather` sao do tipo int.

## Executar no NPAD
```bash
sbatch worker19.sh
```

O script solicita dois nos, com ate quatro tarefas por no, e executa
matrizes quadradas 512, 1024, 2048 e 4096 com 2, 4 e 8 processos.
Os resultados sao gravados em `data/job19_results.csv`.

Depois da execucao:
```bash
python3 plot.py
```

## Metodologia
- Rank 0 inicializa A e x.
- `MPI_Bcast` distribui o vetor x inteiro a todos os processos.
- `MPI_Scatter` distribui blocos contiguos de linhas de A.
- Cada processo calcula suas linhas de y.
- `MPI_Gather` reune os blocos de y no rank 0.
- O tempo paralelo inclui Scatter, calculo local e Gather. O maior tempo
  medido entre os processos e usado como tempo da execucao paralela.
- O tempo sequencial e medido no rank 0 com o mesmo algoritmo e os mesmos dados.
- Speedup = T_sequencial / T_paralelo.
- Eficiencia = Speedup / numero_de_processos.
- `max_error` compara o resultado paralelo com a referencia sequencial.

A matriz e dividida em blocos iguais de linhas. Por isso, os tamanhos M
utilizados no script sao divisiveis por 2, 4 e 8.
