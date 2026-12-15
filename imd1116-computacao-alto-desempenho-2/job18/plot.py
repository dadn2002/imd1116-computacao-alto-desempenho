#!/usr/bin/env python3
import csv
import os
from collections import defaultdict
import matplotlib.pyplot as plt

INPUT = "data/job18_results.csv"
os.makedirs("data", exist_ok=True)

if not os.path.exists(INPUT):
    raise SystemExit(f"Arquivo nao encontrado: {INPUT}. Execute primeiro o worker0.sh.")

runtime = {}
distribution = defaultdict(dict)

with open(INPUT, newline="") as f:
    for row in csv.DictReader(f):
        sources = int(row["source_count"])
        worker = int(row["worker_rank"])
        runtime[sources] = float(row["total_time_s"])
        distribution[sources][worker] = int(row["worker_sources"])

if not runtime:
    raise SystemExit("O CSV nao contem resultados validos.")

xs = sorted(runtime)
ys = [runtime[x] for x in xs]

plt.figure()
plt.plot(xs, ys, marker="o")
plt.xlabel("Numero de fontes sismicas")
plt.ylabel("Tempo total (s)")
plt.title("Job 18 - Tempo de execucao por numero de fontes")
plt.grid(True, linestyle=":")
plt.tight_layout()
plt.savefig("data/tempo_vs_fontes.png", dpi=180)

plt.figure()
workers = sorted({w for values in distribution.values() for w in values})
width = 0.8 / max(1, len(workers))
for index, worker in enumerate(workers):
    offset = (index - (len(workers) - 1) / 2) * width
    values = [distribution[x].get(worker, 0) for x in xs]
    positions = [x + offset for x in range(len(xs))]
    plt.bar(positions, values, width=width, label=f"Worker {worker}")

plt.xticks(range(len(xs)), [str(x) for x in xs])
plt.xlabel("Numero de fontes sismicas")
plt.ylabel("Fontes processadas")
plt.title("Job 18 - Distribuicao dinamica das tarefas")
plt.legend()
plt.grid(axis="y", linestyle=":")
plt.tight_layout()
plt.savefig("data/distribuicao_trabalhadores.png", dpi=180)

print("Graficos gerados:")
print(" - data/tempo_vs_fontes.png")
print(" - data/distribuicao_trabalhadores.png")
