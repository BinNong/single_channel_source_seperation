#!/bin/bash
# Review-5 identity, multi-test and oracle evaluations; run on the GPU server.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/data/experiment/venv_bss/bin/python}"
BASE='openset_cse_h32_l4_bs16_lr0.001_alpha1.0_seed{}_best'
STRONG='openset_cse_h64_l6_bs8_lr0.001_alpha1.0_seed{}_strong_best'

"$PYTHON" dump_identity_scores.py --seeds 42,43,44,45,46 --base "$BASE"
"$PYTHON" dump_identity_scores.py --seeds 42,43,44 \
    --base "$STRONG" --tag strong_h64_l6
"$PYTHON" eval_multiseed_ta.py
"$PYTHON" eval_oracle_mixture.py --seeds 42,43,44,45,46 --base "$BASE"
"$PYTHON" eval_oracle_mixture.py --seeds 42,43,44 \
    --base "$STRONG" --tag strong_h64_l6
