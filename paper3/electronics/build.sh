#!/bin/bash
set -euo pipefail
export PATH="/Library/TeX/texbin:$PATH"
cd "$(dirname "$0")"
export TEXMFHOME="$PWD/texmf"
TARGET=main
if [[ "${1:-}" == "cover" ]]; then
    TARGET=cover_letter
fi
pdflatex -interaction=nonstopmode "$TARGET.tex"
pdflatex -interaction=nonstopmode "$TARGET.tex"
rm -f *.aux *.log *.out *.toc *.bbl *.blg *.spl
printf 'OK -> %s\n' "$(pwd)/${TARGET}.pdf"
