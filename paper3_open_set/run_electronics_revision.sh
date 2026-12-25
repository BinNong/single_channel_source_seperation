#!/bin/bash
# Electronics revision experiments. Run from the GPU server project directory.
# Usage: bash run_electronics_revision.sh baseline|strong|bs8|all
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-/data/experiment/venv_bss/bin/python}"
MODE="${1:-all}"
SEEDS="42,43,44"
STRONG_BASE='openset_cse_h64_l6_bs8_lr0.001_alpha1.0_seed{}_strong_best'
TAG='strong_h64_l6'
BS8_BASE='openset_cse_h32_l4_bs8_lr0.001_alpha1.0_seed{}_bs8_best'
BS8_TAG='baseline_bs8'

if [[ "$MODE" == "baseline" || "$MODE" == "all" ]]; then
    "$PYTHON" eval_same_mixture_paired.py --seeds 42,43,44,45,46
    "$PYTHON" eval_oracle_mixture.py --seeds 42,43,44,45,46
    "$PYTHON" eval_blind_snr_ta.py
    "$PYTHON" eval_unknown_classes_ta.py
    "$PYTHON" dump_identity_scores.py --seeds 42,43,44,45,46
    "$PYTHON" eval_alignment_identity_bootstrap.py
    "$PYTHON" eval_multiseed_ta.py
fi

if [[ "$MODE" == "strong" || "$MODE" == "all" ]]; then
    for seed in 42 43 44; do
        ckpt="${STRONG_BASE/\{\}/$seed}"
        ckpt="${ckpt%_best}"
        ckpt="checkpoints/${ckpt}_last.pt"
        resume=()
        if [[ -f "$ckpt" ]]; then
            resume=(--resume "$ckpt")
        fi
        "$PYTHON" train.py --hidden 64 --layers 6 --batch_size 8 \
            --epochs 100 --train_samples 2000 --val_samples 400 \
            --seed "$seed" --name strong "${resume[@]}" \
            2>&1 | tee -a "results/electronics_strong_train_s${seed}.log"
    done
    "$PYTHON" dump_ta_scores.py --seeds "$SEEDS" \
        --base "$STRONG_BASE" --tag "$TAG" \
        2>&1 | tee "results/electronics_${TAG}_dump.log"
    "$PYTHON" eval_protocol_split_ta.py --seeds "$SEEDS" \
        --base "$STRONG_BASE" --tag "$TAG" \
        2>&1 | tee "results/electronics_${TAG}_protocol.log"
    "$PYTHON" eval_same_mixture_paired.py --seeds "$SEEDS" \
        --base "$STRONG_BASE" --tag "$TAG" \
        2>&1 | tee "results/electronics_${TAG}_paired.log"
    "$PYTHON" eval_oracle_mixture.py --seeds "$SEEDS" \
        --base "$STRONG_BASE" --tag "$TAG" \
        2>&1 | tee "results/electronics_${TAG}_oracle.log"
    "$PYTHON" dump_identity_scores.py --seeds "$SEEDS" \
        --base "$STRONG_BASE" --tag "$TAG" \
        2>&1 | tee "results/electronics_${TAG}_identity.log"
fi

if [[ "$MODE" == "bs8" || "$MODE" == "all" ]]; then
    for seed in 42 43 44; do
        ckpt="${BS8_BASE/\{\}/$seed}"
        ckpt="${ckpt%_best}"
        ckpt="checkpoints/${ckpt}_last.pt"
        resume=()
        if [[ -f "$ckpt" ]]; then
            resume=(--resume "$ckpt")
        fi
        "$PYTHON" train.py --batch_size 8 --epochs 100 \
            --train_samples 2000 --val_samples 400 \
            --seed "$seed" --name bs8 "${resume[@]}" \
            2>&1 | tee -a "results/electronics_baseline_bs8_train_s${seed}.log"
    done
    "$PYTHON" dump_ta_scores.py --seeds "$SEEDS" \
        --base "$BS8_BASE" --tag "$BS8_TAG" \
        2>&1 | tee "results/electronics_${BS8_TAG}_dump.log"
    "$PYTHON" eval_protocol_split_ta.py --seeds "$SEEDS" \
        --base "$BS8_BASE" --tag "$BS8_TAG" \
        2>&1 | tee "results/electronics_${BS8_TAG}_protocol.log"
    "$PYTHON" eval_same_mixture_paired.py --seeds "$SEEDS" \
        --base "$BS8_BASE" --tag "$BS8_TAG" \
        2>&1 | tee "results/electronics_${BS8_TAG}_paired.log"
    "$PYTHON" dump_identity_scores.py --seeds "$SEEDS" \
        --base "$BS8_BASE" --tag "$BS8_TAG" \
        2>&1 | tee "results/electronics_${BS8_TAG}_identity.log"
    "$PYTHON" compare_batch_controls.py \
        2>&1 | tee "results/electronics_batch_controls.log"
fi
