#!/bin/bash
set -euo pipefail

if ! command -v pandoc >/dev/null 2>&1; then
    echo "Pandoc nao encontrado. Instale/carregue o modulo correspondente."
    exit 1
fi

pandoc RELATORIO.md -o data/RELATORIO_JOB18.pdf
echo "Relatorio gerado em data/RELATORIO_JOB18.pdf"
