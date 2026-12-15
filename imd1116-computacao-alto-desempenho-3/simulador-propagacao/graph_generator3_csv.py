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

COLOR_SUSCEPTIBLE = "#58a6ff"  # Azul GitHub
COLOR_INFECTED = "#f85149"  # Vermelho/coral GitHub
COLOR_RECOVERED = "#3fb950"  # Verde GitHub


def main():
  parser = argparse.ArgumentParser(
      description=(
          "Plota as curvas SIR (0..300) a partir de um arquivo CSV (tema GitHub"
          " Dark)."
      )
  )
  parser.add_argument(
      "csv_path",
      nargs="?",
      type=Path,
      default=Path("sir_0_300.csv"),
      help="Caminho para o arquivo CSV (padrão: sir_0_300.csv)",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=Path("sir_0_300_dark.png"),
      help="Caminho da imagem de saída (padrão: sir_0_300_dark.png)",
  )
  args = parser.parse_args()

  df = pd.read_csv(args.csv_path, sep=None, engine="python")
  df["iteracao"] = pd.to_numeric(df["iteracao"])
  for col in ["suscetiveis", "infectados", "recuperados"]:
    df[col] = pd.to_numeric(df[col])

  fig, ax = plt.subplots(figsize=(10, 6))
  fig.patch.set_facecolor(BG_CANVAS)
  ax.set_facecolor(BG_PLOT)

  ax.plot(
      df["iteracao"],
      df["suscetiveis"],
      label="Suscetíveis",
      color=COLOR_SUSCEPTIBLE,
      linewidth=2,
  )
  ax.plot(
      df["iteracao"],
      df["infectados"],
      label="Infectados",
      color=COLOR_INFECTED,
      linewidth=2,
  )
  ax.plot(
      df["iteracao"],
      df["recuperados"],
      label="Recuperados",
      color=COLOR_RECOVERED,
      linewidth=2,
  )

  # Destaca o pico de infectados no intervalo fornecido
  idx_pico = df["infectados"].idxmax()
  iter_pico = df.loc[idx_pico, "iteracao"]
  val_pico = df.loc[idx_pico, "infectados"]
  ax.scatter(
      [iter_pico],
      [val_pico],
      color=COLOR_INFECTED,
      edgecolor=TEXT_PRIMARY,
      s=55,
      zorder=5,
  )
  ax.annotate(
      f"Pico: {int(val_pico):,} (iter {int(iter_pico)})",
      xy=(iter_pico, val_pico),
      xytext=(12, 10),
      textcoords="offset points",
      color=TEXT_PRIMARY,
      fontsize=9,
      bbox=dict(
          boxstyle="round,pad=0.3",
          facecolor=BG_CANVAS,
          edgecolor=COLOR_INFECTED,
          alpha=0.9,
      ),
  )

  ax.set_title(
      "EXAMPLE: Evolução do Modelo SIR (Iterações 0 a 300)",
      color=TEXT_PRIMARY,
      fontsize=13,
      pad=12,
  )
  ax.set_xlabel("Iteração", color=TEXT_PRIMARY)
  ax.set_ylabel("População", color=TEXT_PRIMARY)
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