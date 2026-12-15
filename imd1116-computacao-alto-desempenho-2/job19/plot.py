#!/usr/bin/env python3
import csv
from collections import defaultdict
import matplotlib.pyplot as plt

rows = []
with open("data/job19_results.csv", newline="") as f:
    for row in csv.DictReader(f):
        rows.append({
            "n": int(row["M"]),
            "p": int(row["processes"]),
            "serial": float(row["serial_s"]),
            "parallel": float(row["parallel_s"]),
            "speedup": float(row["speedup"]),
            "efficiency": float(row["efficiency"]),
        })

if not rows:
    raise SystemExit("Nenhum resultado encontrado em data/job19_results.csv")

# Tempo paralelo em funcao do tamanho da matriz.
plt.figure()
for p in sorted({r["p"] for r in rows}):
    subset = sorted((r for r in rows if r["p"] == p), key=lambda r: r["n"])
    plt.plot([r["n"] for r in subset],
             [r["parallel"] for r in subset],
             marker="o", label=f"{p} processos")
plt.xlabel("Dimensao da matriz (M=N)")
plt.ylabel("Tempo paralelo medio (s)")
plt.title("Job19 - Tempo paralelo vs. tamanho da matriz")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("data/job19_tempo.png", dpi=160)

# Speedup.
plt.figure()
for p in sorted({r["p"] for r in rows}):
    subset = sorted((r for r in rows if r["p"] == p), key=lambda r: r["n"])
    plt.plot([r["n"] for r in subset],
             [r["speedup"] for r in subset],
             marker="o", label=f"{p} processos")
plt.xlabel("Dimensao da matriz (M=N)")
plt.ylabel("Speedup (Tserial / Tparalelo)")
plt.title("Job19 - Speedup")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("data/job19_speedup.png", dpi=160)

# Eficiencia.
plt.figure()
for p in sorted({r["p"] for r in rows}):
    subset = sorted((r for r in rows if r["p"] == p), key=lambda r: r["n"])
    plt.plot([r["n"] for r in subset],
             [r["efficiency"] for r in subset],
             marker="o", label=f"{p} processos")
plt.xlabel("Dimensao da matriz (M=N)")
plt.ylabel("Eficiencia (Speedup / P)")
plt.title("Job19 - Eficiencia paralela")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("data/job19_eficiencia.png", dpi=160)

print("Graficos gerados em data/: job19_tempo.png, job19_speedup.png, job19_eficiencia.png")
