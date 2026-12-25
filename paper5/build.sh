#!/bin/bash
# Compile the official IEEE Access main/flat source or cover letter twice.
# Usage: bash build.sh [flat|cover|letter]
set -euo pipefail
export PATH="/Library/TeX/texbin:$PATH"

case "${1:-}" in
    cover)  TARGET=cover_letter.tex ;;
    flat)   TARGET=main_flat.tex ;;
    letter) TARGET=letter.tex ;;     # WCL version (IEEEtran)
    *)      TARGET=main.tex ;;
esac

cd "$(dirname "$0")"
if [[ "${1:-}" == "cover" ]]; then
    xelatex -interaction=nonstopmode -halt-on-error "$TARGET"
    xelatex -interaction=nonstopmode -halt-on-error "$TARGET"
else
    # Official ieeeaccess main/flat; archived WCL letter uses IEEEtran.
    # pdflatex is required by the vendored IEEE Access fonts.
    pdflatex -interaction=nonstopmode -halt-on-error "$TARGET"
    pdflatex -interaction=nonstopmode -halt-on-error "$TARGET"
fi

# Clean intermediate files (keep .tex, .pdf, .bst, .cls, .sty, figures/)
rm -f *.aux *.log *.out *.toc *.bbl *.blg *.xdv *.spl missfont.log
echo "OK -> $(pwd)/${TARGET%.tex}.pdf"
