#!/bin/bash
set -euo pipefail

# Lista dos arquivos que serão incluídos no HTML.
# Edite somente esta lista para adicionar ou remover arquivos.
FILES=(
    "job15.cu"
    "data/output_2278612.log"
    "data/results_2278612.csv"
    "data/results_2278612.txt"
    )

OUTPUT_DIR="pdf"
HTML_FILE="${OUTPUT_DIR}/blur_cuda_npp_report.html"

mkdir -p "$OUTPUT_DIR"

{
    echo '<html><head><meta charset="UTF-8"><style>body { font-family: monospace; background-color: #1e1e1e; color: #d4d4d4; padding: 20px; } pre { white-space: pre-wrap; word-wrap: break-word; }</style></head><body>'

    for INPUT_FILE in "${FILES[@]}"; do
        if [ ! -f "$INPUT_FILE" ]; then
            echo "AVISO: arquivo não encontrado: $INPUT_FILE" >&2
            continue
        fi

        echo '<pre>'
        echo "=== FILE: $INPUT_FILE ==="
        echo ""
        sed \
            -e 's/\&/\&amp;/g' \
            -e 's/</\&lt;/g' \
            -e 's/>/\&gt;/g' \
            "$INPUT_FILE"
        echo '</pre>'
        echo ''
    done

    echo '</body></html>'
} > "$HTML_FILE"

echo "Arquivo HTML gerado: $HTML_FILE"
