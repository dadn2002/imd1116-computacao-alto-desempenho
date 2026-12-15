import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Paleta inspirada no GitHub Dark Mode (Primer)
BG_CANVAS = "#0d1117"
BG_PLOT = "#161b22"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"
GRID_COLOR = "#30363d"

COLOR_LINE = "#58a6ff"  # Azul GitHub
COLOR_POINTS = "#3fb950"  # Verde GitHub


def main():
  parser = argparse.ArgumentParser(
      description=(
          "Plota o tempo de execução MPI + OpenMP por tamanho de entrada (n)."
      )
  )
  parser.add_argument(
      "csv_path",
      nargs="?",
      type=Path,
      default=Path("tempo_mpi_openmp.csv"),
      help="Caminho para o arquivo CSV (padrão: tempo_mpi_openmp.csv)",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=Path("tempo_mpi_openmp_dark.png"),
      help="Caminho da imagem de saída (padrão: tempo_mpi_openmp_dark.png)",
  )
  args = parser.parse_args()

  df = pd.read_csv(args.csv_path, sep=None, engine="python")
  df["n"] = pd.to_numeric(df["n"])
  df["tempo_s"] = pd.to_numeric(df["tempo_s"])

  resumo = (
      df.groupby(["n", "processos", "threads"], as_index=False)["tempo_s"]
      .agg(["mean", "std"])
      .reset_index()
  )

  p = int(df["processos"].iloc[0]) if "processos" in df.columns else "?"
  t = int(df["threads"].iloc[0]) if "threads" in df.columns else "?"

  fig, ax = plt.subplots(figsize=(10, 6))
  fig.patch.set_facecolor(BG_CANVAS)
  ax.set_facecolor(BG_PLOT)

  # Pontos individuais de cada repetição
  ax.scatter(
      df["n"],
      df["tempo_s"],
      color=COLOR_POINTS,
      alpha=0.8,
      s=45,
      zorder=3,
      label="Repetições individuais",
  )

  # Curva da média com barra de erro (desvio padrão)
  ax.errorbar(
      resumo["n"],
      resumo["mean"],
      yerr=resumo["std"],
      fmt="-o",
      color=COLOR_LINE,
      ecolor=TEXT_MUTED,
      elinewidth=1.5,
      capsize=4,
      linewidth=2,
      markersize=7,
      zorder=4,
      label="Média (± desvio padrão)",
  )

  ax.set_title(
      f"Tempo de Execução MPI + OpenMP ({p} processos × {t} threads)",
      color=TEXT_PRIMARY,
      fontsize=13,
      pad=12,
  )
  ax.set_xlabel("Tamanho (n)", color=TEXT_PRIMARY)
  ax.set_ylabel("Tempo (s)", color=TEXT_PRIMARY)
  ax.set_xticks(resumo["n"])
  ax.tick_params(colors=TEXT_MUTED)

  for spine in ax.spines.values():
    spine.set_color(GRID_COLOR)

  ax.grid(True, linestyle="--", alpha=0.6, color=GRID_COLOR)

  legend = ax.legend(
      facecolor=BG_CANVAS, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY
  )
  legend.get_frame().set_alpha(0.9)

  plt.tight_layout()
  plt.savefig(args.output, dpi=300, facecolor=fig.get_facecolor())
  plt.show()


if __name__ == "__main__":
  main()