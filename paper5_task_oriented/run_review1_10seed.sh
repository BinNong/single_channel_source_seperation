#!/bin/bash
# Review 1: extend the four main configurations and two primary R2.4 controls
# from seeds 42-46 to independent training seeds 47-51.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -x /data/experiment/venv_bss/bin/python3 ]]; then
    export PATH=/data/experiment/venv_bss/bin:$PATH
fi
PYTHON="${PYTHON:-python3}"
MODE="${1:-all}"
SEEDS="${SEEDS:-47 48 49 50 51}"
OUT="${OUT:-results/review1_10seed}"
FORCE="${FORCE:-0}"
mkdir -p "$OUT" results/review1_logs

run_one () {
    local name="$1" seed="$2" lambda_mse="$3" lambda_ser="$4" sigma="$5" loss="$6"
    local run="slot_h64_l4_k13_bs16_lr0.001_${name}_s${seed}"
    local ckpt="checkpoints/${run}_best.pt"
    local eval_json="${OUT}/eval_${run}.json"
    local log="results/review1_logs/${run}.log"
    if [[ "$FORCE" == "1" || ! -f "$ckpt" ]]; then
        echo "=== TRAIN $name seed=$seed ==="
        "$PYTHON" train.py --arch slot \
            --epochs 100 --train_samples 2000 --val_samples 400 \
            --batch_size 16 --lr 1e-3 --seed "$seed" \
            --lambda_sep 1.0 --lambda_mse "$lambda_mse" --lambda_ser "$lambda_ser" \
            --ser_sigma2 "$sigma" --ser_loss_type "$loss" \
            --name "$name" 2>&1 | tee "$log"
    else
        echo "=== SKIP existing $ckpt (FORCE=1 to retrain) ==="
    fi
    if [[ "$FORCE" == "1" || ! -f "$eval_json" ]]; then
        "$PYTHON" evaluate.py --checkpoint "$ckpt" --n_per_cell 100 \
            --ser_comp --out_dir "$OUT" 2>&1 | tee -a "$log"
    else
        echo "=== SKIP existing $eval_json ==="
    fi
}

if [[ "$MODE" == "smoke" ]]; then
    "$PYTHON" train.py --arch slot --epochs 1 --train_samples 64 \
        --val_samples 32 --batch_size 8 --seed 47 --num_workers 0 \
        --lambda_ser 1.0 --name r10_smoke
    "$PYTHON" evaluate.py \
        --checkpoint checkpoints/slot_h64_l4_k13_bs8_lr0.001_r10_smoke_s47_best.pt \
        --n_per_cell 4 --ser_comp --out_dir results/review1_smoke/10seed
    exit 0
fi

if [[ "$MODE" == "all" || "$MODE" == "primary" ]]; then
    for seed in $SEEDS; do
        run_one mse "$seed" 1.0 0.0 0.1 ser
        run_one ser_mse "$seed" 1.0 1.0 0.1 ser
    done
fi
if [[ "$MODE" == "all" || "$MODE" == "remaining" ]]; then
    for seed in $SEEDS; do
        run_one sisdr "$seed" 0.0 0.0 0.1 ser
        run_one ser "$seed" 0.0 1.0 0.1 ser
        run_one r24_s0.5 "$seed" 0.0 1.0 0.5 ser
        run_one ber "$seed" 0.0 1.0 0.1 ber
    done
fi

if [[ "$MODE" == "all" ]]; then
    "$PYTHON" aggregate_review1_10seed.py
else
    echo "Partial matrix complete. Run 'bash run_review1_10seed.sh all' after the remaining arms exist."
fi
