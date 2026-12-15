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

COLOR_CALC = "#58a6ff"  # Azul GitHub
COLOR_COMM = "#f85149"  # Vermelho/coral GitHub
COLOR_ACCENT = "#3fb950"  # Verde GitHub


def main():
  parser = argparse.ArgumentParser(
      description=(
          "Plota o tempo de cálculo e comunicação (overhead MPI) por tamanho"
          " de entrada (n)."
      )
  )
  parser.add_argument(
      "csv_path",
      nargs="?",
      type=Path,
      default=Path("overhead_mpi_openmp.csv"),
      help="Caminho para o arquivo CSV (padrão: overhead_mpi_openmp.csv)",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=Path("overhead_mpi_openmp_dark.png"),
      help="Caminho da imagem de saída (padrão: overhead_mpi_openmp_dark.png)",
  )
  args = parser.parse_args()

  df = pd.read_csv(args.csv_path, sep=None, engine="python")
  cols = [
      "n",
      "calculo_max_s",
      "calculo_min_s",
      "comunicacao_max_s",
      "comunicacao_min_s",
  ]
  for c in cols:
    df[c] = pd.to_numeric(df[c])

  resumo = df.groupby("n", as_index=False)[cols[1:]].mean()
  resumo["overhead_pct_max"] = (
      resumo["comunicacao_max_s"]
      / (resumo["calculo_max_s"] + resumo["comunicacao_max_s"])
      * 100.0
  )

  fig, (ax1, ax2) = plt.subplots(
      1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.35, 1]}
  )
  fig.patch.set_facecolor(BG_CANVAS)

  for ax in (ax1, ax2):
    ax.set_facecolor(BG_PLOT)
    ax.tick_params(colors=TEXT_MUTED)
    for spine in ax.spines.values():
      spine.set_color(GRID_COLOR)
    ax.grid(True, linestyle="--", alpha=0.6, color=GRID_COLOR)

  # Painel 1: Tempo médio de cálculo e comunicação (com faixa min-max)
  ax1.plot(
      resumo["n"],
      resumo["calculo_max_s"],
      "-o",
      color=COLOR_CALC,
      linewidth=2,
      markersize=7,
      label="Cálculo (média do max)",
  )
  ax1.fill_between(
      resumo["n"],
      resumo["calculo_min_s"],
      resumo["calculo_max_s"],
      color=COLOR_CALC,
      alpha=0.18,
      label="Faixa cálculo (min–max)",
  )

  ax1.plot(
      resumo["n"],
      resumo["comunicacao_max_s"],
      "-s",
      color=COLOR_COMM,
      linewidth=2,
      markersize=7,
      label="Comunicação (média do max)",
  )
  ax1.fill_between(
      resumo["n"],
      resumo["comunicacao_min_s"],
      resumo["comunicacao_max_s"],
      color=COLOR_COMM,
      alpha=0.22,
      label="Faixa comunicação (min–max)",
  )

  ax1.set_title(
      "Tempo de Cálculo vs. Comunicação por n", color=TEXT_PRIMARY, fontsize=12
  )
  ax1.set_xlabel("Tamanho (n)", color=TEXT_PRIMARY)
  ax1.set_ylabel("Tempo (s)", color=TEXT_PRIMARY)
  ax1.set_xticks(resumo["n"])
  leg1 = ax1.legend(
      facecolor=BG_CANVAS, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY
  )
  leg1.get_frame().set_alpha(0.9)

  # Painel 2: Percentual de comunicação no caminho crítico (max)
  bars = ax2.bar(
      resumo["n"].astype(str),
      resumo["overhead_pct_max"],
      color=COLOR_COMM,
      alpha=0.85,
      edgecolor=GRID_COLOR,
      width=0.55,
  )
  ax2.set_title(
      "Peso da Comunicação (% de calc_max + comm_max)",
      color=TEXT_PRIMARY,
      fontsize=12,
  )
  ax2.set_xlabel("Tamanho (n)", color=TEXT_PRIMARY)
  ax2.set_ylabel("Comunicação (%)", color=TEXT_PRIMARY)
  ax2.set_ylim(0, max(resumo["overhead_pct_max"]) * 1.25)

  for bar, pct in zip(bars, resumo["overhead_pct_max"]):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.4,
        f"{pct:.1f}%",
        ha="center",
        va="bottom",
        color=TEXT_PRIMARY,
        fontsize=9.5,
        fontweight="bold",
    )

  fig.suptitle(
      "Análise de Overhead MPI + OpenMP (4 processos × 8 threads, 500 iterações)",
      color=TEXT_PRIMARY,
      fontsize=13.5,
      y=0.98,
  )
  plt.tight_layout(rect=[0, 0, 1, 0.94])
  plt.savefig(args.output, dpi=300, facecolor=fig.get_facecolor())
  plt.show()


if __name__ == "__main__":
  main()