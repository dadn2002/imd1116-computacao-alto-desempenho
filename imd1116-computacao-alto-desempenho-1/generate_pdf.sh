#!/bin/bash

# Verifica se o arquivo de entrada foi fornecido
if [ -z "$1" ]; then
    echo "Uso: $0 <caminho/arquivo_fonte.c>"
    exit 1
fi

INPUT_FILE="$1"

# Obtém o nome do diretório pai (ex: 'job1') para usar como base do nome do arquivo
DIRNAME=$(dirname "$INPUT_FILE")
BASENAME=$(basename "$DIRNAME")

# Caso o script seja executado diretamente na raiz (sem diretório), 
# usa o nome do arquivo sem a extensão .c
if [ "$BASENAME" = "." ] || [ "$BASENAME" = "/" ]; then
    FILENAME=$(basename -- "$INPUT_FILE")
    BASENAME="${FILENAME%.*}"
fi

# Remove tudo a partir do primeiro '_' (ex: job3.2_solved vira job3.2)
BASENAME="${BASENAME%%_*}"

# Diretórios e caminhos de saída
OUTPUT_DIR="pdf"
HTML_FILE="${OUTPUT_DIR}/${BASENAME}.html"
PDF_FILE="${OUTPUT_DIR}/${BASENAME}.pdf"

# Garante que o diretório de saída exista
mkdir -p "$OUTPUT_DIR"

# 1. Gera o HTML estilizado
IMAGE_FILE="${DIRNAME}/image.png"
HTML_IMAGE_TAG=""

if [ -f "$IMAGE_FILE" ]; then
    cp "$IMAGE_FILE" "${OUTPUT_DIR}/${BASENAME}_image.png"
    ABS_IMG_PATH="$(pwd)/${OUTPUT_DIR}/${BASENAME}_image.png"
    HTML_IMAGE_TAG="<hr><h3>Gráfico:</h3><img src=\"file://$ABS_IMG_PATH\" style=\"max-width:100%; height:auto; margin-top:20px;\">"
fi

(
    echo '<html><head><meta charset="UTF-8"><style>body { font-family: monospace; background-color: #1e1e1e; color: #d4d4d4; padding: 20px; } pre { white-space: pre-wrap; word-wrap: break-word; }</style></head><body><pre>'
    echo "=== FILE: $INPUT_FILE ==="
    echo ""
    cat "$INPUT_FILE"
    echo '</pre>'
    echo "$HTML_IMAGE_TAG"
    echo '</body></html>'
) > "$HTML_FILE"

# 2. Converte o HTML gerado para PDF
wkhtmltopdf --enable-local-file-access -q "$HTML_FILE" "$PDF_FILE"

# 3. Limpa o arquivo HTML intermediário
rm "$HTML_FILE"

echo "Arquivo gerado com sucesso: $PDF_FILE"