"""Deployment-faithful blind-SNR routing on fully truth-anchored dumps.

The earlier eval_estimated_snr_routing.py predates the truth-anchored dumps
and approximates the ku score/SNR pairing. This script regenerates the exact
mixtures and pairs every estimate with its own score, including both PIT-
aligned ku slots. It also evaluates autocorrelation orders on an independent
validation set before reporting test results.

Usage:
  ../.venv_verify/bin/python eval_blind_snr_ta.py
Output:
  results/blind_snr_routing_ta.json
  results/blind_snr_estimates_ta.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import config as C
from data_generator_extended import (
    CommBSSOpenSetTestDataset, IDX_TO_MOD,
)
from ood_scores import compute_prototypes, energy_score, prototype_score
from snr_est import estimate_snr_subspace_db

BINS = np.asarray(C.SNR_TEST_POINTS, dtype=np.float64)
BASE = 'openset_cse_h32_l4_bs16_lr0.001_alpha1.0_seed{}_best'
PROTOCOLS = ('kk', 'ku', 'uu')


def ms(values):
    v = np.asarray(values, dtype=np.float64)
    return {'mean': float(v.mean()), 'std': float(v.std()), 'n': int(v.size)}


def auroc_fast(known, unknown):
    known = np.asarray(known, dtype=np.float64).ravel()
    unknown = np.asarray(unknown, dtype=np.float64).ravel()
    nk, nu = len(known), len(unknown)
    ranks = rankdata(np.concatenate([known, unknown]), method='average')
    return float((ranks[nk:].sum() - nu * (nu + 1) / 2) / (nk * nu))


def nearest_bins(estimates):
    idx = np.argmin(np.abs(estimates[:, None] - BINS[None, :]), axis=1)
    return BINS[idx]


def weighted_auroc(known, unknown, known_bins, unknown_bins):
    num, den = 0.0, 0.0
    per_bin = {}
    for b in BINS:
        mk, mu = known_bins == b, unknown_bins == b
        nk, nu = int(mk.sum()), int(mu.sum())
        if nk < 5 or nu < 5:
            continue
        value = auroc_fast(known[mk], unknown[mu])
        weight = nk * nu
        num += weight * value
        den += weight
        per_bin[str(int(b))] = {
            'auroc': value, 'n_known': nk, 'n_unknown': nu,
        }
    return {'value': num / den if den else float('nan'), 'per_bin': per_bin}


def build_data(n_per_snr, n_per_snr_uu, seed):
    common = dict(
        n_per_snr=n_per_snr, snr_points=C.SNR_TEST_POINTS,
        signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE, seed=seed,
    )
    datasets = {
        'kk': CommBSSOpenSetTestDataset(protocol='kk', **common),
        'ku': CommBSSOpenSetTestDataset(protocol='ku', **common),
        'uu': CommBSSOpenSetTestDataset(
            protocol='uu', n_per_snr=n_per_snr_uu,
            snr_points=C.SNR_TEST_POINTS, signal_length=C.SIGNAL_LENGTH,
            sample_rate=C.SAMPLE_RATE, seed=seed, carrier_freq_2=2005.0,
        ),
    }
    out = {}
    for protocol, ds in datasets.items():
        n = len(ds)
        row = {
            'wave': np.empty((n, C.SIGNAL_LENGTH), dtype=np.complex64),
            'snr': np.empty(n, dtype=np.float64),
            'mod1': np.empty(n, dtype=np.int64),
            'mod2': np.empty(n, dtype=np.int64),
            'ood1': np.empty(n, dtype=bool),
            'ood2': np.empty(n, dtype=bool),
        }
        for i, sample in enumerate(ds.samples):
            row['wave'][i] = sample['mixture'].numpy()[0]
            row['snr'][i] = sample['snr']
            for key, source_key in (('mod1', 'mod1_idx'), ('mod2', 'mod2_idx'),
                                    ('ood1', 'mod1_is_ood'), ('ood2', 'mod2_is_ood')):
                row[key][i] = sample[source_key]
        out[protocol] = row
        print(f'  {protocol}: {n} mixtures (seed {seed})', flush=True)
    return out


def estimate_all(data, orders):
    estimates = {p: {order: np.empty(len(d['snr'])) for order in orders}
                 for p, d in data.items()}
    for protocol, d in data.items():
        start = time.time()
        for i, wave in enumerate(d['wave']):
            for order in orders:
                estimates[protocol][order][i] = estimate_snr_subspace_db(
                    wave, n_lags=order,
                )
        print(f'  estimated {protocol}: {len(d["snr"])} mixtures, '
              f'orders {orders}, {time.time() - start:.1f} s', flush=True)
    return estimates


def quality(true_snr, estimate):
    true_snr = np.asarray(true_snr)
    estimate = np.asarray(estimate)
    err = estimate - true_snr
    out = {'overall': {
        'n': len(err), 'bias': float(err.mean()), 'std': float(err.std()),
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'energy_fraction': float((estimate <= 0).mean()),
    }}
    for b in BINS:
        mask = true_snr == b
        e = err[mask]
        out[str(int(b))] = {
            'n': int(mask.sum()), 'bias': float(e.mean()),
            'std': float(e.std()),
            'rmse': float(np.sqrt(np.mean(e ** 2))),
            'energy_fraction': float((estimate[mask] <= 0).mean()),
            'route_decision_change_vs_oracle': float(
                ((estimate[mask] <= 0) != (b <= 0)).mean()),
        }
    return out


def concatenate_quality(data, estimates, order):
    true_snr = np.concatenate([data[p]['snr'] for p in PROTOCOLS])
    est = np.concatenate([estimates[p][order] for p in PROTOCOLS])
    return quality(true_snr, est)


def pool_estimates(data, estimates, order):
    ku = data['ku']
    to1, to2 = ku['ood1'], ku['ood2']
    return {
        'known': np.tile(estimates['kk'][order], 2),
        'unknown': np.concatenate([
            estimates['ku'][order][to1], estimates['ku'][order][to2],
            estimates['uu'][order], estimates['uu'][order],
        ]),
    }


def verify_dump_alignment(d, data):
    kk, ku, uu = data['kk'], data['ku'], data['uu']
    to1, to2 = ku['ood1'], ku['ood2']
    expected = {
        'known_snr': np.tile(kk['snr'], 2),
        'unknown_snr': np.concatenate([
            ku['snr'][to1], ku['snr'][to2], uu['snr'], uu['snr'],
        ]),
        'known_mods': np.concatenate([kk['mod1'], kk['mod2']]),
        'unknown_mods': np.concatenate([
            ku['mod1'][to1], ku['mod2'][to2], uu['mod1'], uu['mod2'],
        ]),
        'snr_kk': kk['snr'],
    }
    for key, value in expected.items():
        if not np.array_equal(d[key], value):
            raise AssertionError(f'dump/data mismatch: {key}')
    return {key: len(value) for key, value in expected.items()}


def evaluate_seed(seed, data, estimates, orders):
    base = BASE.format(seed)
    d = np.load(os.path.join(C.RESULTS_DIR, base + '_ood_scores_ta.npz'))
    alignment_sizes = verify_dump_alignment(d, data)
    ref = np.load(os.path.join(C.RESULTS_DIR, base + '_refpool_ta.npz'))
    prototypes = compute_prototypes(
        ref['ref_emb'], ref['ref_mods'], C.NUM_KNOWN_CLASSES,
    )
    known_energy = energy_score(d['known_logits'])
    unknown_energy = energy_score(d['unknown_logits'])
    known_prototype = prototype_score(d['known_emb'], prototypes)
    unknown_prototype = prototype_score(d['unknown_emb'], prototypes)
    known_true = d['known_snr'].astype(np.float64)
    unknown_true = d['unknown_snr'].astype(np.float64)

    oracle = weighted_auroc(
        np.where(known_true <= 0, known_energy, known_prototype),
        np.where(unknown_true <= 0, unknown_energy, unknown_prototype),
        known_true, unknown_true,
    )['value']
    out = {'oracle_snr_weighted': oracle, 'orders': {}}
    for order in orders:
        est = pool_estimates(data, estimates, order)
        known_score = np.where(est['known'] <= 0, known_energy, known_prototype)
        unknown_score = np.where(
            est['unknown'] <= 0, unknown_energy, unknown_prototype,
        )
        true_binned = weighted_auroc(
            known_score, unknown_score, known_true, unknown_true,
        )
        estimated_binned = weighted_auroc(
            known_score, unknown_score, nearest_bins(est['known']),
            nearest_bins(est['unknown']),
        )
        out['orders'][str(order)] = {
            'weighted_true_snr_bins': true_binned['value'],
            'weighted_estimated_snr_bins': estimated_binned['value'],
            'global_pooled': auroc_fast(known_score, unknown_score),
            'true_bin_detail': true_binned['per_bin'],
            'estimated_bin_detail': estimated_binned['per_bin'],
        }
    return out, alignment_sizes


def pair_rmse(data, estimates, order):
    rows = {}
    for protocol, d in data.items():
        keys = np.asarray([
            f'{IDX_TO_MOD[int(a)]}+{IDX_TO_MOD[int(b)]}'
            for a, b in zip(d['mod1'], d['mod2'])
        ])
        for key in sorted(set(keys.tolist())):
            mask = keys == key
            err = estimates[protocol][order][mask] - d['snr'][mask]
            rows[f'{protocol}:{key}'] = {
                'n': int(mask.sum()),
                'rmse': float(np.sqrt(np.mean(err ** 2))),
            }
    values = np.asarray([row['rmse'] for row in rows.values()])
    return {
        'per_pair': rows,
        'summary': {
            'n_pairs': len(rows), 'median': float(np.median(values)),
            'min': float(values.min()), 'max': float(values.max()),
            'min_pair': min(rows, key=lambda k: rows[k]['rmse']),
            'max_pair': max(rows, key=lambda k: rows[k]['rmse']),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--orders', default='32,64,128')
    ap.add_argument('--validation-seed', type=int, default=77777)
    ap.add_argument('--validation-n', type=int, default=64,
                    help='Requested kk/ku/uu mixtures per validation SNR')
    ap.add_argument('--out', default=os.path.join(
        C.RESULTS_DIR, 'blind_snr_routing_ta.json'))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    orders = [int(s) for s in args.orders.split(',')]
    start = time.time()

    print('Building independent validation mixtures', flush=True)
    val_data = build_data(args.validation_n, args.validation_n,
                          args.validation_seed)
    val_est = estimate_all(val_data, orders)
    val_quality = {str(order): concatenate_quality(val_data, val_est, order)
                   for order in orders}
    selected = min(orders, key=lambda order: (
        val_quality[str(order)]['overall']['rmse'], order))
    print(f'Validation-selected autocorrelation order: {selected}', flush=True)
    del val_data, val_est

    print('Building deterministic test mixtures', flush=True)
    test_data = build_data(192, 96, 99999)
    test_est = estimate_all(test_data, orders)
    test_quality = {str(order): concatenate_quality(test_data, test_est, order)
                    for order in orders}
    protocol_quality = {
        str(order): {p: quality(test_data[p]['snr'], test_est[p][order])
                     for p in PROTOCOLS}
        for order in orders
    }

    per_seed, alignment = {}, {}
    for seed in seeds:
        per_seed[str(seed)], alignment[str(seed)] = evaluate_seed(
            seed, test_data, test_est, orders,
        )
        print(f'  seed {seed}: oracle={per_seed[str(seed)]["oracle_snr_weighted"]:.4f}, '
              f'blind L={selected} weighted='
              f'{per_seed[str(seed)]["orders"][str(selected)]["weighted_true_snr_bins"]:.4f}, '
              f'pooled={per_seed[str(seed)]["orders"][str(selected)]["global_pooled"]:.4f}',
              flush=True)

    across = {'oracle_snr_weighted': ms([
        row['oracle_snr_weighted'] for row in per_seed.values()])}
    for order in orders:
        across[str(order)] = {}
        for metric in ('weighted_true_snr_bins', 'weighted_estimated_snr_bins',
                       'global_pooled'):
            across[str(order)][metric] = ms([
                row['orders'][str(order)][metric]
                for row in per_seed.values()
            ])

    all_true = np.concatenate([test_data[p]['snr'] for p in PROTOCOLS])
    all_est = np.concatenate([test_est[p][selected] for p in PROTOCOLS])
    route_fractions = quality(all_true, all_est)
    payload = {
        'experiment': 'blind mixture-SNR routing on fully truth-anchored dumps',
        'config': {
            'seeds': seeds, 'test_seed': 99999,
            'validation_seed': args.validation_seed,
            'test_mixtures_per_snr': {'kk': 192, 'ku': 192, 'uu': 96},
            'requested_validation_mixtures_per_snr': args.validation_n,
            'orders': orders, 'selected_order': selected,
            'selection_rule': 'minimum overall validation RMSE; lower order breaks ties',
            'routing': 'legacy frozen rule: Energy <=0 dB, prototype >0 dB',
            'reference_fit': 'TA kk reference pool, seed 88888',
            'dump_alignment': 'exact regenerated-mixture identity; no ku bijection approximation',
        },
        'dump_alignment_sizes': alignment,
        'validation_quality': val_quality,
        'test_quality': test_quality,
        'test_quality_per_protocol': protocol_quality,
        'test_quality_per_modulation_pair': pair_rmse(
            test_data, test_est, selected),
        'route_selection': route_fractions,
        'per_seed': per_seed,
        'across_seeds': across,
        'runtime_s': time.time() - start,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=1)
    np.savez(os.path.join(C.RESULTS_DIR, 'blind_snr_estimates_ta.npz'),
             **{f'{p}_snr': test_data[p]['snr'] for p in PROTOCOLS},
             **{f'{p}_L{order}': test_est[p][order]
                for p in PROTOCOLS for order in orders})
    print(json.dumps(across, indent=1), flush=True)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
