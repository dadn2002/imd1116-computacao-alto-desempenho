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
C_RED = "#f85149"
C_GREEN = "#3fb950"
C_AMBER = "#d29922"
C_PURPLE = "#bc8cff"


def parse_blocks(text: str):
  lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
  api_blocks = []
  kernel_blocks = []
  memsize_blocks = []
  memtime_blocks = []

  i = 0
  while i < len(lines):
    hdr = lines[i]
    if hdr.startswith("Time (%),Total Time (ns),Num Calls,"):
      rows = []
      i += 1
      while i < len(lines) and re.match(r"^\d+(\.\d+)?,", lines[i]):
        parts = lines[i].split(",")
        rows.append({
            "pct": float(parts[0]),
            "total_ns": float(parts[1]),
            "calls": int(parts[2]),
            "avg_ns": float(parts[3]),
            "med_ns": float(parts[4]),
            "min_ns": float(parts[5]),
            "max_ns": float(parts[6]),
            "stddev_ns": float(parts[7]),
            "name": ",".join(parts[8:]),
        })
        i += 1
      api_blocks.append(pd.DataFrame(rows))
    elif hdr.startswith("Time (%),Total Time (ns),Instances,"):
      rows = []
      i += 1
      while i < len(lines) and re.match(r"^\d+(\.\d+)?,", lines[i]):
        parts = lines[i].split(",")
        rows.append({
            "pct": float(parts[0]),
            "total_ns": float(parts[1]),
            "instances": int(parts[2]),
            "avg_ns": float(parts[3]),
            "med_ns": float(parts[4]),
            "min_ns": float(parts[5]),
            "max_ns": float(parts[6]),
            "stddev_ns": float(parts[7]),
            "name": ",".join(parts[8:]),
        })
        i += 1
      kernel_blocks.append(pd.DataFrame(rows))
    elif hdr.startswith("Total (MB),Count,Avg (MB),"):
      rows = []
      i += 1
      while i < len(lines) and re.match(r"^\d+(\.\d+)?,", lines[i]):
        parts = lines[i].split(",")
        rows.append({
            "total_mb": float(parts[0]),
            "count": int(parts[1]),
            "avg_mb": float(parts[2]),
            "med_mb": float(parts[3]),
            "min_mb": float(parts[4]),
            "max_mb": float(parts[5]),
            "stddev_mb": float(parts[6]),
            "operation": ",".join(parts[7:]),
        })
        i += 1
      memsize_blocks.append(pd.DataFrame(rows))
    elif hdr.startswith("Time (%),Total Time (ns),Count,"):
      rows = []
      i += 1
      while i < len(lines) and re.match(r"^\d+(\.\d+)?,", lines[i]):
        parts = lines[i].split(",")
        rows.append({
            "pct": float(parts[0]),
            "total_ms": float(parts[1]) / 1e6,
            "count": int(parts[2]),
            "avg_ms": float(parts[3]) / 1e6,
            "med_ms": float(parts[4]) / 1e6,
            "min_ms": float(parts[5]) / 1e6,
            "max_ms": float(parts[6]) / 1e6,
            "stddev_ms": float(parts[7]) / 1e6,
            "operation": ",".join(parts[8:]),
        })
        i += 1
      memtime_blocks.append(pd.DataFrame(rows))
    else:
      i += 1

  return api_blocks, kernel_blocks, memsize_blocks, memtime_blocks


def main():
  parser = argparse.ArgumentParser(
      description="Plota os dados de profiling CUDA/OpenMP Target Offload."
  )
  parser.add_argument(
      "input_path",
      nargs="?",
      type=Path,
      default=Path("nsys_profile.txt"),
      help="Arquivo com o texto de profiling (padrão: nsys_profile.txt)",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=Path("nsys_profiling_dark.png"),
      help="Imagem de saída (padrão: nsys_profiling_dark.png)",
  )
  args = parser.parse_args()

  text = args.input_path.read_text(encoding="utf-8")
  api_b, kern_b, msize_b, mtime_b = parse_blocks(text)

  fig, axes = plt.subplots(2, 2, figsize=(15, 10))
  fig.patch.set_facecolor(BG_CANVAS)
  for ax in axes.flat:
    ax.set_facecolor(BG_PLOT)
    ax.tick_params(colors=TEXT_MUTED)
    for sp in ax.spines.values():
      sp.set_color(GRID_COLOR)
    ax.grid(True, linestyle="--", alpha=0.55, color=GRID_COLOR)

  runs = ["Execução 1 (Menor volume)", "Execução 2 (Alto volume HtoD/DtoH)"]

  # 1. Top API Calls (tempo total em ms)
  ax = axes[0, 0]
  if len(api_b) >= 2:
    df1 = api_b[0].nlargest(6, "total_ns").iloc[::-1]
    df2 = api_b[1].nlargest(6, "total_ns").iloc[::-1]
    y1 = np.arange(len(df1))
    ax.barh(
        y1 + 0.18,
        df1["total_ns"] / 1e6,
        height=0.36,
        color=C_BLUE,
        label=runs[0],
    )
    ax.set_yticks(y1)
    ax.set_yticklabels(df1["name"], fontsize=8.5, color=TEXT_PRIMARY)

    # Mostra Run 2 em subplot/eixo secundário ou separado por clareza
    ax_top2 = ax.twinx()
    ax_top2.tick_params(axis="y", colors=C_AMBER, labelsize=8)
    ax_top2.spines["top"].set_visible(False)
    ax_top2.spines["left"].set_visible(False)
    ax_top2.spines["right"].set_color(GRID_COLOR)
    ax_top2.barh(
        y1 - 0.18,
        df2.reindex(df1.index, fill_value=0)["total_ns"] / 1e6,
        height=0.36,
        color=C_AMBER,
        alpha=0.85,
        label=runs[1],
    )
    ax.set_xlabel("Tempo Total API (ms)", color=TEXT_PRIMARY)
    ax.set_title(
        "Principais Chamadas CUDA API (ms)", color=TEXT_PRIMARY, fontsize=11.5
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_top2.get_legend_handles_labels()
    leg = ax.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        fontsize=8,
        facecolor=BG_CANVAS,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_PRIMARY,
    )
    leg.get_frame().set_alpha(0.9)

  # 2. Tempo Total de Memória por Operação (ms)
  ax = axes[0, 1]
  if len(mtime_b) >= 2:
    ops = [
        "[CUDA memcpy Host-to-Device]",
        "[CUDA memcpy Device-to-Host]",
        "[CUDA memset]",
    ]
    labels_short = ["HtoD", "DtoH", "Memset"]
    t1 = [
        mtime_b[0].loc[mtime_b[0]["operation"] == op, "total_ms"].sum()
        for op in ops
    ]
    t2 = [
        mtime_b[1].loc[mtime_b[1]["operation"] == op, "total_ms"].sum()
        for op in ops
    ]
    x = np.arange(len(ops))
    w = 0.35
    b1 = ax.bar(x - w / 2, t1, width=w, color=C_BLUE, label=runs[0])
    b2 = ax.bar(x + w / 2, t2, width=w, color=C_RED, label=runs[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, color=TEXT_PRIMARY)
    ax.set_ylabel("Tempo Total (ms)", color=TEXT_PRIMARY)
    ax.set_title(
        "Tempo de Operações de Memória GPU (ms)",
        color=TEXT_PRIMARY,
        fontsize=11.5,
    )
    for bars in (b1, b2):
      for bar in bars:
        h = bar.get_height()
        if h > 0:
          ax.text(
              bar.get_x() + bar.get_width() / 2,
              h + max(t1 + t2) * 0.015,
              f"{h:.0f}",
              ha="center",
              va="bottom",
              fontsize=8,
              color=TEXT_PRIMARY,
          )
    leg = ax.legend(
        facecolor=BG_CANVAS,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.5,
    )
    leg.get_frame().set_alpha(0.9)

  # 3. Volume Total Transferido (MB, escala log)
  ax = axes[1, 0]
  if len(msize_b) >= 2:
    ops = [
        "[CUDA memcpy Host-to-Device]",
        "[CUDA memcpy Device-to-Host]",
        "[CUDA memset]",
    ]
    labels_short = ["HtoD", "DtoH", "Memset"]
    s1 = [
        msize_b[0].loc[msize_b[0]["operation"] == op, "total_mb"].sum()
        for op in ops
    ]
    s2 = [
        msize_b[1].loc[msize_b[1]["operation"] == op, "total_mb"].sum()
        for op in ops
    ]
    x = np.arange(len(ops))
    w = 0.35
    ax.bar(x - w / 2, s1, width=w, color=C_GREEN, label=runs[0])
    ax.bar(x + w / 2, s2, width=w, color=C_PURPLE, label=runs[1])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, color=TEXT_PRIMARY)
    ax.set_ylabel("Volume Total (MB, escala log)", color=TEXT_PRIMARY)
    ax.set_title(
        "Volume de Dados Transferidos (MB)", color=TEXT_PRIMARY, fontsize=11.5
    )
    leg = ax.legend(
        facecolor=BG_CANVAS,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.5,
    )
    leg.get_frame().set_alpha(0.9)

  # 4. Comparação Kernel Principal vs. Memória Total (s)
  ax = axes[1, 1]
  k_times = []
  m_times = []
  for k_df, t_df in zip(kern_b[:2], mtime_b[:2]):
    k_times.append(k_df["total_ns"].max() / 1e9)
    m_times.append(t_df["total_ms"].sum() / 1e3)
  x = np.arange(len(k_times))
  w = 0.35
  ax.bar(
      x - w / 2, k_times, width=w, color=C_GREEN, label="Kernel Principal (s)"
  )
  ax.bar(
      x + w / 2,
      m_times,
      width=w,
      color=C_RED,
      label="Total Operações Memória (s)",
  )
  ax.set_xticks(x)
  ax.set_xticklabels(["Execução 1", "Execução 2"], color=TEXT_PRIMARY)
  ax.set_ylabel("Tempo (s)", color=TEXT_PRIMARY)
  ax.set_title(
      "Custo de Kernel vs. Memória GPU (s)", color=TEXT_PRIMARY, fontsize=11.5
  )
  for idx, (kt, mt) in enumerate(zip(k_times, m_times)):
    ax.text(
        idx - w / 2,
        kt + 0.15,
        f"{kt:.2f}s",
        ha="center",
        color=TEXT_PRIMARY,
        fontsize=8.5,
    )
    ax.text(
        idx + w / 2,
        mt + 0.15,
        f"{mt:.2f}s",
        ha="center",
        color=TEXT_PRIMARY,
        fontsize=8.5,
    )
  leg = ax.legend(
      facecolor=BG_CANVAS,
      edgecolor=GRID_COLOR,
      labelcolor=TEXT_PRIMARY,
      fontsize=8.5,
  )
  leg.get_frame().set_alpha(0.9)

  fig.suptitle(
      "Perfil de Execução GPU (OpenMP Target Offload / CUDA)",
      color=TEXT_PRIMARY,
      fontsize=14,
      y=0.98,
  )
  plt.tight_layout(rect=[0, 0, 1, 0.95])
  plt.savefig(args.output, dpi=300, facecolor=fig.get_facecolor())
  plt.show()


if __name__ == "__main__":
  main()