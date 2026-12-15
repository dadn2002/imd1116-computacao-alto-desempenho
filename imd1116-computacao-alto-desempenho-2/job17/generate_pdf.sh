#!/bin/bash
set -euo pipefail

FILES=(
    "job0.c"
    "worker0.sh"
    "execute0.sh"
    "plot.py"
    "data/results_MPI_Send.csv"
    "data/results_MPI_Bsend.csv"
    "data/results_MPI_Rsend.csv"
    "data/results_MPI_Ssend.csv"
)

OUTPUT_DIR="pdf"
HTML_FILE="${OUTPUT_DIR}/mpi_roundtrip.html"
mkdir -p "$OUTPUT_DIR"

{
    echo '<html><head><meta charset="UTF-8"><style>'
    echo 'body{font-family:monospace;background:#1e1e1e;color:#d4d4d4;padding:20px}'
    echo 'pre{white-space:pre-wrap;overflow-wrap:anywhere;border-bottom:1px solid #555;padding:12px}'
    echo 'h1{font-family:sans-serif} img{max-width:100%}'
    echo '</style></head><body><h1>MPI Round-trip Benchmark</h1>'
    for INPUT_FILE in "${FILES[@]}" data/output_*.log; do
        [ -f "$INPUT_FILE" ] || continue
        echo '<pre>'
        echo "=== FILE: $INPUT_FILE ==="
        sed -e 's/\&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' "$INPUT_FILE"
        echo '</pre>'
    done
    for IMG in data/tempo_vs_tamanho.png data/largura_banda_vs_tamanho.png; do
        if [ -f "$IMG" ]; then
            echo "<h2>${IMG}</h2><img src=\"../${IMG}\">"
        fi
    done
    echo '</body></html>'
} > "$HTML_FILE"

echo "HTML gerado: $HTML_FILE"
