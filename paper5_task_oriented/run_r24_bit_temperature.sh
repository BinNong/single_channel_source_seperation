#!/bin/bash
# Paper 5 — WCL Reviewer 2.4: multi-seed temperature sweep + Gray-bit loss.
#
# New training:
#   sigma2 in {0.05,0.2,0.5,1.0} x seeds 42-46 (20 runs)
#   Gray-bit loss at sigma2=0.1 x seeds 42-46 (5 runs)
# Existing soft-SER sigma2=0.1 results in results/s2 are reused, not retrained.
# All new runs use the original config (c): lambda_sep=1, lambda_mse=0,
# lambda_ser=1.  Set FORCE=1 to recompute existing checkpoints/evaluations.
#
# Server: nohup bash run_r24_bit_temperature.sh all > results/r24_driver.log 2>&1 &
# Local smoke: bash run_r24_bit_temperature.sh smoke
# Resume missing training/evaluation: bash run_r24_bit_temperature.sh eval
set -euo pipefail
cd "$(dirname "$0")"
# Prefer the caller's Python; use the server venv only when it exists.
if [[ -x /data/experiment/venv_bss/bin/python3 ]]; then
    export PATH=/data/experiment/venv_bss/bin:$PATH
fi

MODE="${1:-all}"
PYTHON="${PYTHON:-python3}"
SEEDS="${SEEDS:-42 43 44 45 46}"
FORCE="${FORCE:-0}"
TEMPERATURES=(0.05 0.2 0.5 1.0)
mkdir -p results/r24_logs results/r24_temperature results/r24_bit

run_one () {
    local name="$1" seed="$2" sigma="$3" loss_type="$4" out_dir="$5"
    local run="slot_h64_l4_k13_bs16_lr0.001_${name}_s${seed}"
    local ckpt="checkpoints/${run}_best.pt"
    local eval_json="${out_dir}/eval_${run}.json"
    local log="results/r24_logs/${run}.log"
    if [[ "$FORCE" == "1" || ! -f "$ckpt" ]]; then
        echo "=== TRAIN $name seed=$seed sigma2=$sigma loss=$loss_type ==="
        "$PYTHON" train.py --arch slot \
            --epochs 100 --train_samples 2000 --val_samples 400 \
            --batch_size 16 --lr 1e-3 --seed "$seed" \
            --lambda_sep 1.0 --lambda_mse 0.0 --lambda_ser 1.0 \
            --ser_sigma2 "$sigma" --ser_loss_type "$loss_type" \
            --name "$name" 2>&1 | tee "$log"
    else
        echo "=== SKIP existing $ckpt (FORCE=1 to retrain) ==="
    fi
    if [[ "$FORCE" == "1" || ! -f "$eval_json" ]]; then
        echo "=== EVAL $run ==="
        "$PYTHON" evaluate.py --checkpoint "$ckpt" --n_per_cell 100 \
            --ser_comp --out_dir "$out_dir" 2>&1 | tee -a "$log"
    else
        echo "=== SKIP existing $eval_json ==="
    fi
}

if [[ "$MODE" == "smoke" ]]; then
    "$PYTHON" train.py --arch slot --lambda_ser 1.0 --ser_loss_type ber \
        --epochs 1 --train_samples 64 --val_samples 32 --batch_size 8 \
        --seed 42 --num_workers 0 --name smoke_ber
    "$PYTHON" evaluate.py \
        --checkpoint checkpoints/slot_h64_l4_k13_bs8_lr0.001_smoke_ber_s42_best.pt \
        --n_per_cell 4 --ser_comp --out_dir results/ber_pilot_smoke
    exit 0
fi

if [[ "$MODE" == "all" || "$MODE" == "temperature" || "$MODE" == "eval" ]]; then
    for sigma in "${TEMPERATURES[@]}"; do
        for seed in $SEEDS; do
            run_one "r24_s${sigma}" "$seed" "$sigma" ser results/r24_temperature
        done
    done
fi

if [[ "$MODE" == "all" || "$MODE" == "bit" || "$MODE" == "eval" ]]; then
    for seed in $SEEDS; do
        run_one ber "$seed" 0.1 ber results/r24_bit
    done
fi

"$PYTHON" aggregate_r24.py
