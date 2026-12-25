"""
Paper 3 — Truly paired same-mixture OOD analysis (Electronics revision).

For every ku mixture m, form exactly ONE within-mixture comparison
(U_m vs K_m), where U and K are the dataset-truth OOD and known sources after
PIT content alignment. The paired same-mixture statistic is

  A_pair = mean_m [ 1(U_m > K_m) + 0.5 * 1(U_m = K_m) ].

This is distinct from the previously reported conventional Mann-Whitney AUROC,
which compares every known source with every unknown source across mixtures.
Both statistics are reported here for clarity.

Statistical inference resamples MIXTURES, not individual scores. The same
resampled mixture indices are shared by all five training seeds, preserving
dependence from the common test set. Training-seed variability is summarized
separately as mean +/- population std. A paired within-mixture sign-flip test
assesses H0: A_pair = 0.5. Per-SNR analyses use the same cluster bootstrap.

Outputs raw paired scores per seed so later analyses need no model inference.

Usage:
  python eval_same_mixture_paired.py --smoke
  python eval_same_mixture_paired.py
Output:
  results/paired_same_mixture_seed{seed}.npz
  results/paired_same_mixture.json (smoke: paired_same_mixture_smoke.json)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import config as C
from data_generator_extended import CommBSSOpenSetTestDataset
from ta_common import (
    BASE, BINS, METHODS6, ODIN_EPS, ODIN_T, _build_model_from_ckpt,
    _collect_predictions, collect_odin, truth_labels, slot_scores,
    wavg_table, ms, round4,
)

OUT = os.path.join(C.RESULTS_DIR, 'paired_same_mixture.json')
N_BOOT = 2000
N_SIGN_FLIP = 5000
BOOT_SEED = 20261213


def build_ku(n_per_snr, batch_size):
    ds = CommBSSOpenSetTestDataset(
        protocol='ku', n_per_snr=n_per_snr, snr_points=C.SNR_TEST_POINTS,
        signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE, seed=99999)
    return DataLoader(ds, batch_size=batch_size, num_workers=2), ds


def paired_pools(sc, tr, snr, methods=METHODS6):
    to1, to2 = tr['ood1'], tr['ood2']
    known, unknown = {}, {}
    for m in methods:
        a, b = sc['1'][m], sc['2'][m]
        known[m] = np.where(to1, b, a)
        unknown[m] = np.where(to1, a, b)
        assert np.array_equal(to1, ~to2)
    return ({'scores': known, 'snr': snr},
            {'scores': unknown, 'snr': snr})


def paired_wins(known, unknown):
    diff = np.asarray(unknown) - np.asarray(known)
    return (diff > 0).astype(np.float64) + 0.5 * (diff == 0)


def clustered_five_seed_boot(wins, n_boot=N_BOOT, seed=BOOT_SEED):
    """wins: [n_seeds, n_mixtures]; common mixture resampling across seeds."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, wins.shape[1], size=(n_boot, wins.shape[1]))
    per_seed_draws = wins[:, idx].mean(axis=2)
    five_seed_draws = per_seed_draws.mean(axis=0)
    return {
        'observed_seed_mean': float(wins.mean()),
        'ci95': [float(x) for x in np.percentile(five_seed_draws, [2.5, 97.5])],
        'n_boot': n_boot,
        'unit': 'mixture; identical indices shared across training seeds',
    }


def paired_sign_flip(wins, observed, n_flip=N_SIGN_FLIP, seed=BOOT_SEED):
    """Paired K/U label flips within each mixture, shared across seeds."""
    rng = np.random.default_rng(seed + 1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flip, wins.shape[1]))
    centered = wins - 0.5
    null = np.abs((centered[None, :, :] * signs[:, None, :]).mean(axis=(1, 2)))
    extreme = abs(observed - 0.5)
    return float((1 + np.count_nonzero(null >= extreme)) / (n_flip + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--base', default=BASE,
                    help='Checkpoint/dump basename with one {} for the seed')
    ap.add_argument('--tag', default='',
                    help='Output suffix; prevents overwriting baseline results')
    ap.add_argument('--n_per_snr', type=int, default=192)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--reuse_dumps', action='store_true')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if args.smoke:
        seeds, args.n_per_snr = seeds[:1], 8
    tag = f'_{args.tag}' if args.tag else ''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[paired same-mixture] seeds={seeds} n={args.n_per_snr} '
          f'device={device} reuse={args.reuse_dumps}')

    per_seed = {}
    wins_by_method = {m: [] for m in METHODS6}
    for seed in seeds:
        dump_path = os.path.join(
            C.RESULTS_DIR, f'paired_same_mixture{tag}_seed{seed}.npz')
        if args.reuse_dumps and os.path.exists(dump_path):
            with np.load(dump_path) as d:
                known = {m: d[f'known_{m}'] for m in METHODS6}
                unknown = {m: d[f'unknown_{m}'] for m in METHODS6}
                snr = d['snr']
            conventional = None
        else:
            loader, ds = build_ku(args.n_per_snr, args.batch_size)
            tr = truth_labels(ds)
            model = _build_model_from_ckpt(
                os.path.join(C.CHECKPOINT_DIR, args.base.format(seed) + '.pt'), device)
            rp = np.load(os.path.join(
                C.RESULTS_DIR, args.base.format(seed) + '_refpool_ta.npz'))
            pred = _collect_predictions(model, loader, device)
            odin = collect_odin(model, loader, device, ODIN_T, ODIN_EPS)
            sc = slot_scores(pred, odin, rp['ref_emb'], rp['ref_mods'], METHODS6)
            K, U = paired_pools(sc, tr, pred['snr'])
            known, unknown, snr = K['scores'], U['scores'], K['snr']
            conventional = wavg_table(K, U, METHODS6)
            np.savez(dump_path,
                     **{f'known_{m}': known[m] for m in METHODS6},
                     **{f'unknown_{m}': unknown[m] for m in METHODS6},
                     snr=snr)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        seed_wins = {m: paired_wins(known[m], unknown[m]) for m in METHODS6}
        for m in METHODS6:
            wins_by_method[m].append(seed_wins[m])
        per_seed[str(seed)] = {
            'paired_overall': {m: float(seed_wins[m].mean()) for m in METHODS6},
            'paired_per_snr': {
                str(int(b)): {m: float(seed_wins[m][snr == b].mean())
                              for m in METHODS6} for b in BINS
            },
            'conventional_cross_mixture': conventional,
        }
        print(f"seed {seed}: paired " + ' '.join(
            f'{m}={per_seed[str(seed)]["paired_overall"][m]:.4f}'
            for m in ('energy', 'mahalanobis', 'prototype')))

    across = {'paired_overall': {}, 'paired_per_snr': {}}
    inference = {'overall': {}, 'per_snr': {}}
    for m in METHODS6:
        wins = np.stack(wins_by_method[m])
        across['paired_overall'][m] = ms(wins.mean(axis=1))
        boot = clustered_five_seed_boot(wins)
        boot['paired_sign_flip_p_vs_chance'] = paired_sign_flip(
            wins, boot['observed_seed_mean'])
        inference['overall'][m] = boot
        for b in BINS:
            key = str(int(b))
            mask = snr == b
            across['paired_per_snr'].setdefault(key, {})[m] = ms(
                wins[:, mask].mean(axis=1))
            if len(seeds) == 5:
                inference['per_snr'].setdefault(key, {})[m] = \
                    clustered_five_seed_boot(wins[:, mask], seed=BOOT_SEED + int(b) + 10)

    out = {
        'experiment': 'within-mixture paired OOD comparisons',
        'definition': 'A_pair=mean_m[1(U_m>K_m)+0.5*1(U_m=K_m)]; '
                      'one comparison per ku mixture',
        'distinction': 'conventional_cross_mixture is the previous '
                       'Mann-Whitney AUROC over all cross-mixture K/U pairs',
        'config': {
            'seeds': seeds, 'test_seed': 99999, 'n_per_snr': args.n_per_snr,
            'n_mixtures': int(len(snr)), 'reference_fit': 'TA refpool seed 88888',
            'bootstrap': N_BOOT, 'sign_flip': N_SIGN_FLIP,
            'inference_unit': 'mixture, shared resampling across seeds',
            'smoke': bool(args.smoke),
        },
        'per_seed': per_seed,
        'across_seeds': across,
        'statistical_inference': inference,
    }
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = OUT.replace('.json', f'{tag}.json')
    if args.smoke:
        path = path.replace('.json', '_smoke.json')
    with open(path, 'w') as f:
        json.dump(round4(out), f, indent=1)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
