#!/bin/bash
set -euo pipefail

# Lista dos arquivos que serão incluídos no HTML.
# Edite somente esta lista para adicionar ou remover arquivos.
all_pdfs=(
    "job12/job12.c"
    "job12/data/output_2209993.log"
    "job13/job13.c"
    "job13/data/output_2210013.log"
    "job14/job14.cu"
    "job14/data/output_2216516.log"
    "job15/job15.cu"
    "job15/data/output_2278612.log"
    "job15/data/results_2278612.csv"
    "job16/job16.cu"
    "job16/data/job16_2278643.log"
    "job16/data/job16_results.csv"
    "job17/mpi_send.c"
    "job17/mpi_bsend.c"
    "job17/mpi_ssend.c"
    "job17/mpi_rsend.c"
    "job17/data/send.csv"
    "job17/data/bsend.csv"
    "job17/data/rsend.csv"
    "job17/data/ssend.csv"
    "job17/data/output_2280722.log"
    "job17/data/results_MPI_SEND.csv"
    "job18/job18.cu"
    "job18/data/output_2280783.log"
    "job18/data/job18_results.csv"
    "job19/job19.c"
    "job19/data/job19_results.csv"
    "job19/data/output_2280801.log"
)

FILES=("${all_pdfs[@]}")

OUTPUT_DIR="pdf"
HTML_FILE="${OUTPUT_DIR}/funny_name.html"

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