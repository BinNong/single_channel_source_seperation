#!/bin/bash
# =============================================================================
# Paper 5 — S1 mismatch quantification (no retraining; server-side).
#
# Re-scores the 15 MSE-anchored checkpoints with paper-5's evaluate.py,
# which reports compensated SER and Gray-mapped BER (ser_comp.py, shared
# decisions), plus the compensated mixture baseline on the same grid.
# Train the three architectures into checkpoints/ first; S1_CKPT_DIR can
# point to an archived checkpoint set from the original experiment.
#
# Results go to results/s1_mismatch/ (SER+BER, n_per_cell=100 per plan v2
# O8); archived raw/compensated JSONs are untouched.
#
# Usage: bash run_ser_comp.sh [n_per_cell]     (default 100)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")"
if [[ -x /data/experiment/venv_bss/bin/python3 ]]; then
    export PATH=/data/experiment/venv_bss/bin:$PATH
fi
N_PER_CELL=${1:-100}
S1_CKPT_DIR="${S1_CKPT_DIR:-$PWD/checkpoints}"
mkdir -p results/s1_mismatch results/ser
shopt -s nullglob
CKPTS=("$S1_CKPT_DIR"/*_mse_s4[2-6]_best.pt)
if [[ ${#CKPTS[@]} -ne 15 ]]; then
    echo "ERROR: expected 15 S1 checkpoints in $S1_CKPT_DIR; found ${#CKPTS[@]}."
    echo "See README.md for the three-architecture training commands."
    exit 1
fi

echo "=== Compensated mixture baseline, SER+BER (n_per_cell=$N_PER_CELL) ==="
python ser_comp.py --n_per_cell "$N_PER_CELL"

for ckpt in "${CKPTS[@]}"; do
    name=$(basename "$ckpt" _best.pt)
    out="results/s1_mismatch/eval_${name}.json"
    if [[ -f "$out" ]]; then echo "skip $name (done)"; continue; fi
    echo "=== $name (n_per_cell=$N_PER_CELL, compensated SER+BER) ==="
    python evaluate.py --checkpoint "$ckpt" --ser_comp \
        --n_per_cell "$N_PER_CELL" --out_dir results/s1_mismatch 2>&1 | tail -5
done
echo "All S1 mismatch evals done."
