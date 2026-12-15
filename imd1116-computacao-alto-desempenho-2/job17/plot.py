#!/usr/bin/env python3
import csv
import glob
import os
import matplotlib.pyplot as plt

os.makedirs("data", exist_ok=True)
series = {}

for filename in sorted(glob.glob("data/results_MPI_*.csv")):
    name = os.path.basename(filename).replace("results_", "").replace(".csv", "")
    xs, ys = [], []
    with open(filename, newline="") as f:
        for row in csv.reader(line for line in f if not line.startswith("#")):
            if not row or row[0] == "message_bytes":
                continue
            try:
                xs.append(int(row[0]))
                ys.append(float(row[3]))
            except (ValueError, IndexError):
                continue
    if xs:
        series[name] = (xs, ys)

if not series:
    raise SystemExit("Nenhum CSV encontrado em data/results_MPI_*.csv")

plt.figure()
for name, (xs, ys) in series.items():
    plt.plot(xs, ys, marker="o", label=name)
plt.xscale("log", base=2)
plt.yscale("log")
plt.xlabel("Tamanho da mensagem (bytes)")
plt.ylabel("Tempo medio por round-trip (us)")
plt.title("MPI: tempo de ida e volta por tamanho de mensagem")
plt.grid(True, which="both", linestyle=":")
plt.legend()
plt.tight_layout()
plt.savefig("data/tempo_vs_tamanho.png", dpi=180)

plt.figure()
for name, (xs, ys) in series.items():
    # Throughput aproximado da ida e volta: 2 * bytes / tempo.
    throughput = [2 * x / (y * 1e-6) / 1e6 for x, y in zip(xs, ys)]
    plt.plot(xs, throughput, marker="o", label=name)
plt.xscale("log", base=2)
plt.xlabel("Tamanho da mensagem (bytes)")
plt.ylabel("Largura de banda efetiva (MB/s)")
plt.title("MPI: largura de banda efetiva por tamanho de mensagem")
plt.grid(True, which="both", linestyle=":")
plt.legend()
plt.tight_layout()
plt.savefig("data/largura_banda_vs_tamanho.png", dpi=180)

print("Graficos gerados em data/:")
print(" - tempo_vs_tamanho.png")
print(" - largura_banda_vs_tamanho.png")
