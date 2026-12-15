# Job 18 — Escalonador Líder–Trabalhador (MPI + CUDA)

## Organização

- `job18.cu`: mestre MPI, trabalhadores MPI e kernels CUDA de propagação de onda.
- `worker0.sh`: compila e executa no Slurm.
- `execute0.sh`: submete o job com `sbatch`.
- `plot.py`: gera gráficos a partir do CSV.
- `RELATORIO.md`: descrição do algoritmo, deadlock e análise esperada.
- `data/`: resultados e gráficos gerados durante a execução.

## Modelo de execução

O programa exige pelo menos 3 processos MPI:

- Rank 0: mestre/escalonador; distribui fontes e coleta resultados.
- Ranks 1 em diante: trabalhadores; cada um executa uma simulação CUDA para a fonte recebida.

O `worker0.sh` usa 3 processos MPI e 2 GPUs: um mestre e dois trabalhadores.

## Compilação e execução manual

No ambiente do cluster, com CUDA e MPI carregados:

```bash
nvcc -O3 -std=c++14 -ccbin mpicxx job18.cu -o job18
mkdir -p data
srun --ntasks=3 --gpu-bind=none ./job18 500 500 1000
python3 plot.py
```

Argumentos: `NX NZ NT`. Os experimentos variam automaticamente o número de fontes: 4, 8, 16, 32 e 64.

Para submeter via Slurm:

```bash
chmod +x worker0.sh execute0.sh
./execute0.sh
```

## CSV

`data/job18_results.csv` usa uma linha por trabalhador e experimento. Colunas:

- `source_count`: número de fontes do experimento.
- `processes`, `workers`: processos MPI totais e trabalhadores.
- `nx`, `nz`, `nt`: dimensões da malha e passos temporais.
- `total_time_s`: tempo total do experimento, medido pelo mestre.
- `completed_sources`: fontes concluídas.
- `worker_rank`, `worker_sources`: rank e número de fontes processadas.
- `worker_compute_s`: soma dos tempos de cálculo daquele trabalhador.
- `worker_avg_max_amplitude`: média da amplitude máxima final das fontes do trabalhador.

Os tempos reais devem ser obtidos executando o job no cluster. Nenhum resultado de desempenho é pré-preenchido.

## Ajustes

Para aumentar a malha ou o número de passos, altere os argumentos de execução em `worker0.sh`. Para alterar os números de fontes, modifique `source_counts` em `job18.cu`.
