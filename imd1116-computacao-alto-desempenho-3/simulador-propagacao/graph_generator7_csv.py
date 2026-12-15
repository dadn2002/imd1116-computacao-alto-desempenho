import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta GitHub Dark Mode (Primer)
BG_CANVAS = "#0d1117"
BG_PLOT = "#161b22"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"
GRID_COLOR = "#30363d"

C_BLUE = "#58a6ff"
C_AMBER = "#d29922"
C_GREEN = "#3fb950"

API_HEADER = (
    "Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max"
    " (ns),StdDev (ns),Name"
)


def extract_api_blocks(text: str) -> list[pd.DataFrame]:
  lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
  blocks = []
  i = 0
  while i < len(lines):
    if lines[i].startswith(API_HEADER):
      rows = []
      i += 1
      while i < len(lines) and re.match(r"^\d+(\.\d+)?,", lines[i]):
        parts = lines[i].split(",")
        rows.append({
            "pct": float(parts[0]),
            "total_ns": float(parts[1]),
            "total_ms": float(parts[1]) / 1e6,
            "calls": int(parts[2]),
            "avg_ms": float(parts[3]) / 1e6,
            "med_ms": float(parts[4]) / 1e6,
            "min_ms": float(parts[5]) / 1e6,
            "max_ms": float(parts[6]) / 1e6,
            "stddev_ms": float(parts[7]) / 1e6,
            "name": ",".join(parts[8:]),
        })
        i += 1
      blocks.append(pd.DataFrame(rows))
    else:
      i += 1
  return blocks


def main():
  parser = argparse.ArgumentParser(
      description=(
          "Plota a 1ª e a 5ª entrada (blocos de API CUDA) do arquivo .txt."
      )
  )
  parser.add_argument(
      "txt_path",
      nargs="?",
      type=Path,
      default=Path("nsys_profile.txt"),
      help="Caminho para o arquivo .txt (padrão: nsys_profile.txt)",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=Path("entrada_1_e_5_dark.png"),
      help="Caminho da imagem de saída (padrão: entrada_1_e_5_dark.png)",
  )
  args = parser.parse_args()

  text = args.txt_path.read_text(encoding="utf-8")
  blocks = extract_api_blocks(text)

  # A 1ª entrada é o índice 0 e a 5ª entrada no arquivo é o índice 1 entre os blocos de API
  if len(blocks) < 2:
    raise ValueError(
        f"Esperava pelo menos 2 blocos de API no arquivo, mas encontrei"
        f" {len(blocks)}."
    )

  entry_1 = blocks[0].sort_values("total_ms", ascending=True)
  entry_5 = blocks[1].sort_values("total_ms", ascending=True)

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
  fig.patch.set_facecolor(BG_CANVAS)

  for ax in (ax1, ax2):
    ax.set_facecolor(BG_PLOT)
    ax.tick_params(colors=TEXT_MUTED)
    for sp in ax.spines.values():
      sp.set_color(GRID_COLOR)
    ax.grid(True, axis="x", linestyle="--", alpha=0.55, color=GRID_COLOR)

  # 1ª entrada (bloco 1)
  y1 = np.arange(len(entry_1))
  bars1 = ax1.barh(y1, entry_1["total_ms"], color=C_BLUE, height=0.65)
  ax1.set_yticks(y1)
  ax1.set_yticklabels(entry_1["name"], color=TEXT_PRIMARY, fontsize=8.5)
  ax1.set_xlabel("Tempo Total (ms)", color=TEXT_PRIMARY)
  ax1.set_title(
      "1ª Entrada — API CUDA (Execução 1)", color=TEXT_PRIMARY, fontsize=11.5
  )
  max1 = entry_1["total_ms"].max() if len(entry_1) else 1
  for bar, (_, row) in zip(bars1, entry_1.iterrows()):
    w = bar.get_width()
    ax1.text(
        w + max1 * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{w:.1f} ms ({row['pct']:.1f}%)",
        va="center",
        ha="left",
        color=TEXT_PRIMARY,
        fontsize=8,
    )
  ax1.set_xlim(0, max1 * 1.28)

  # 5ª entrada (bloco 5)
  y5 = np.arange(len(entry_5))
  bars5 = ax2.barh(y5, entry_5["total_ms"], color=C_AMBER, height=0.65)
  ax2.set_yticks(y5)
  ax2.set_yticklabels(entry_5["name"], color=TEXT_PRIMARY, fontsize=8.5)
  ax2.set_xlabel("Tempo Total (ms)", color=TEXT_PRIMARY)
  ax2.set_title(
      "5ª Entrada — API CUDA (Execução 2)", color=TEXT_PRIMARY, fontsize=11.5
  )
  max5 = entry_5["total_ms"].max() if len(entry_5) else 1
  for bar, (_, row) in zip(bars5, entry_5.iterrows()):
    w = bar.get_width()
    ax2.text(
        w + max5 * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{w:.1f} ms ({row['pct']:.1f}%)",
        va="center",
        ha="left",
        color=TEXT_PRIMARY,
        fontsize=8,
    )
  ax2.set_xlim(0, max5 * 1.28)

  fig.suptitle(
      "Comparação da 1ª e 5ª Entrada do Arquivo .txt",
      color=TEXT_PRIMARY,
      fontsize=13.5,
      y=0.98,
  )
  plt.tight_layout(rect=[0, 0, 1, 0.94])
  plt.savefig(args.output, dpi=300, facecolor=fig.get_facecolor())
  plt.show()


if __name__ == "__main__":
  main()