"""
Paper 3 — Pooled routed-detector metrics and scale calibration (TA dumps).

Complements routed_threshold_eval_ta.py, whose headline operating metrics are
pair-weighted across SNR bins. This script reports the distinct GLOBAL pooled
quantities requested in the SPL review:

  * full-pool raw routed AUROC (energy <=0 dB, prototype >0 dB);
  * full-pool AUROC after per-scorer known-ECDF rank normalization;
  * 20 split-half repetitions of global AUROC, Det@tau, FRR, FPR95, OSCR and
    joint accuracy for both raw and known-ECDF-normalized routed scores.

ECDF maps are fitted on the calibration known half only (unknown-free). This
is the split-half operational variant C; the disjoint-reference raw-score
variant B remains the headline calibration in routed_threshold_eval_ta.py.

Usage:
  ../.venv_verify/bin/python eval_routed_pooled_ta.py
Output:
  results/routed_pooled_metrics_ta.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import routed_threshold_eval as rte
import routed_threshold_eval_ta as rta
from open_set_metrics import auroc, fpr_at_95_tpr, oscr

OUT = os.path.join(rte.RESULTS_DIR, 'routed_pooled_metrics_ta.json')


def global_metrics(sk, su, correct_k, tau):
    return {
        'auroc': auroc(sk, su),
        'det': float((su > tau).mean()),
        'frr': float((sk > tau).mean()),
        'fpr95': fpr_at_95_tpr(sk, su),
        'oscr': oscr(correct_k, sk, su),
        'joint_acc': float((((sk <= tau) & correct_k).sum() + (su > tau).sum())
                           / (len(sk) + len(su))),
    }


def ecdf(values):
    ordered = np.sort(values)
    return lambda x: np.searchsorted(ordered, x, side='right') / len(ordered)


def normalized_scores(data, cal_idx):
    maps = {m: ecdf(data['scores'][m][0][cal_idx])
            for m in ('energy', 'prototype')}
    k_lo = data['k_snr'] <= rte.SNR_ROUTE_THRESHOLD
    u_lo = data['u_snr'] <= rte.SNR_ROUTE_THRESHOLD
    sk = np.where(k_lo, maps['energy'](data['scores']['energy'][0]),
                  maps['prototype'](data['scores']['prototype'][0]))
    su = np.where(u_lo, maps['energy'](data['scores']['energy'][1]),
                  maps['prototype'](data['scores']['prototype'][1]))
    return sk, su


def split_repetitions(data, bins, normalized):
    rng = np.random.default_rng(rte.SPLIT_SEED)
    rows = []
    for _ in range(rte.N_SPLITS):
        cal_idx, ev_idx = rte.stratified_half_split(data['k_snr'], bins, rng)
        if normalized:
            sk, su = normalized_scores(data, cal_idx)
        else:
            sk, su = data['scores']['routed']
        tau = float(np.percentile(sk[cal_idx], rte.TAU_QUANTILE))
        rows.append(global_metrics(sk[ev_idx], su, data['correct_k'][ev_idx], tau))
    return {key: {'mean': float(np.mean([r[key] for r in rows])),
                  'split_std': float(np.std([r[key] for r in rows]))}
            for key in rows[0]}


def aggregate(per_seed):
    metrics = next(iter(per_seed.values())).keys()
    return {
        metric: {
            'mean': float(np.mean([row[metric]['mean'] for row in per_seed.values()])),
            'std': float(np.std([row[metric]['mean'] for row in per_seed.values()])),
            'mean_split_std': float(np.mean([
                row[metric]['split_std'] for row in per_seed.values()])),
        }
        for metric in metrics
    }


def main():
    data = {s: rta.load_seed_ta(s) for s in rta.SEEDS}
    bins = rte.snr_bins(data[rta.SEEDS[0]])
    full, split_raw, split_normalized = {}, {}, {}
    for seed, d in data.items():
        raw_k, raw_u = d['scores']['routed']
        norm_k, norm_u = normalized_scores(
            d, np.arange(len(d['k_snr'])))
        full[seed] = {
            'raw_pooled_auroc': auroc(raw_k, raw_u),
            'known_ecdf_pooled_auroc': auroc(norm_k, norm_u),
        }
        split_raw[seed] = split_repetitions(d, bins, normalized=False)
        split_normalized[seed] = split_repetitions(d, bins, normalized=True)
        print(f"seed {seed}: raw={full[seed]['raw_pooled_auroc']:.4f} "
              f"ECDF={full[seed]['known_ecdf_pooled_auroc']:.4f}")

    out = {
        'experiment': 'global pooled routed metrics, raw and known-ECDF calibrated',
        'config': {
            'seeds': rta.SEEDS, 'routing': 'energy <=0 dB; prototype >0 dB',
            'tau_quantile': rte.TAU_QUANTILE, 'n_splits': rte.N_SPLITS,
            'split_seed': rte.SPLIT_SEED,
            'distinction': 'global pooled metrics here; pair-weighted per-SNR '
                           'metrics remain in routed_threshold_metrics_ta.json',
        },
        'full_pool': {
            'per_seed': full,
            'across_seeds': {
                key: {'mean': float(np.mean([full[s][key] for s in full])),
                      'std': float(np.std([full[s][key] for s in full]))}
                for key in ('raw_pooled_auroc', 'known_ecdf_pooled_auroc')
            },
        },
        'split_half_global': {
            'per_seed': {'raw': split_raw, 'known_ecdf': split_normalized},
            'across_seeds': {
                'raw': aggregate(split_raw),
                'known_ecdf': aggregate(split_normalized),
            },
        },
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out['full_pool']['across_seeds'], indent=1))
    print(f'Saved {OUT}')


if __name__ == '__main__':
    main()
