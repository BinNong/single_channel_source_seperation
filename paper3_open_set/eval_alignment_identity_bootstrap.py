"""Mixture-paired bootstrap for the identity-certified 2x2 alignment study.

The same resampled kk/ku/uu mixtures are used for every cell, training seed and
scorer. Incorrect PIT membership is reconstructed from the recorded raw PIT
swap, and repeat-wise SNR labels are applied only after resampling, preserving
the original deterministic failure geometry.

Usage:
  ../.venv_verify/bin/python eval_alignment_identity_bootstrap.py
Output:
  results/alignment_2x2_identity_ci.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import config as C
from ta_common import BASE, BINS, METHODS6

METRICS = METHODS6 + ['routed', 'oracle']
BOOT_SEED = 20261213


def auroc(known, unknown):
    known = np.asarray(known, dtype=np.float64).ravel()
    unknown = np.asarray(unknown, dtype=np.float64).ravel()
    nk, nu = len(known), len(unknown)
    ranks = rankdata(np.concatenate([known, unknown]))
    return float((ranks[nk:].sum() - nu * (nu + 1) / 2) / (nk * nu))


def ms(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'std': float(values.std()),
            'n': len(values)}


def load_data(seed, base):
    path = os.path.join(C.RESULTS_DIR, base.format(seed) + '_identity_scores.npz')
    d = np.load(path)
    out = {}
    for protocol in ('kk', 'ku', 'uu'):
        out[protocol] = {
            'snr': d[f'{protocol}_snr'].astype(np.float64),
            'ood1': d[f'{protocol}_ood1'],
            'ood2': d[f'{protocol}_ood2'],
            'swap': d[f'{protocol}_pit_swap'],
            'scores': {
                slot: {method: d[f'{protocol}_{method}_{slot}']
                       for method in METHODS6}
                for slot in ('1', '2')
            },
        }
    return out


def pool_scores(data, protocol, indices, pit_correct):
    if protocol == 'kk':
        scores = {
            method: np.concatenate([
                data['scores']['1'][method][indices],
                data['scores']['2'][method][indices],
            ]) for method in METHODS6
        }
        return scores, np.tile(data['snr'][indices], 2)

    snr = data['snr'][indices]
    if protocol == 'uu':
        scores = {
            method: np.concatenate([
                data['scores']['1'][method][indices],
                data['scores']['2'][method][indices],
            ]) for method in METHODS6
        }
        return scores, np.tile(snr, 2)

    ood1, ood2, swap = data['ood1'][indices], data['ood2'][indices], data['swap'][indices]
    if pit_correct:
        mask1, mask2 = ood1, ood2
    else:
        mask1 = np.where(swap, ood2, ood1)
        mask2 = np.where(swap, ood1, ood2)
    scores = {
        method: np.concatenate([
            data['scores']['1'][method][indices][mask1],
            data['scores']['2'][method][indices][mask2],
        ]) for method in METHODS6
    }
    return scores, np.concatenate([snr[mask1], snr[mask2]])


def evaluate_cells(data, indices):
    known, known_snr = pool_scores(data['kk'], 'kk', indices['kk'], True)
    unknown_ku, snr_ku = pool_scores(data['ku'], 'ku', indices['ku'], True)
    unknown_ku_wrong, snr_ku_wrong = pool_scores(
        data['ku'], 'ku', indices['ku'], False)
    unknown_uu, snr_uu = pool_scores(data['uu'], 'uu', indices['uu'], True)
    correct_unknown = {
        method: np.concatenate([unknown_ku[method], unknown_uu[method]])
        for method in METHODS6
    }
    incorrect_unknown = {
        method: np.concatenate([unknown_ku_wrong[method], unknown_uu[method]])
        for method in METHODS6
    }
    unknown_snr_correct = np.concatenate([snr_ku, snr_uu])
    unknown_snr_incorrect = np.concatenate([snr_ku_wrong, snr_uu])
    out = {}
    for snr_correct in (True, False):
        bins = known_snr if snr_correct else np.repeat(data['kk']['snr'][indices['kk']], 2)
        for pit_correct in (True, False):
            unknown = correct_unknown if pit_correct else incorrect_unknown
            unknown_snr = unknown_snr_correct if pit_correct else unknown_snr_incorrect
            key = f'snr_{"correct" if snr_correct else "incorrect"}_' \
                  f'pit_{"correct" if pit_correct else "incorrect"}'
            num = {method: 0.0 for method in METRICS}
            den = 0.0
            for b in BINS:
                mk, mu = bins == b, unknown_snr == b
                nk, nu = int(mk.sum()), int(mu.sum())
                if nk < 5 or nu < 5:
                    continue
                aucs = {method: auroc(known[method][mk], unknown[method][mu])
                        for method in METHODS6}
                aucs['routed'] = aucs['energy' if b <= 0 else 'prototype']
                aucs['oracle'] = max(aucs[method] for method in METHODS6)
                weight = nk * nu
                for method in METRICS:
                    num[method] += weight * aucs[method]
                den += weight
            out[key] = {method: num[method] / den for method in METRICS}
    return out


def effects(cells):
    out = {}
    for method in METRICS:
        a = cells['snr_correct_pit_correct'][method]
        b = cells['snr_correct_pit_incorrect'][method]
        c = cells['snr_incorrect_pit_correct'][method]
        d = cells['snr_incorrect_pit_incorrect'][method]
        out[method] = {
            'snr_mismatch_main_effect': (c + d) / 2 - (a + b) / 2,
            'pit_misanchor_main_effect': (b + d) / 2 - (a + c) / 2,
            'interaction': d - c - b + a,
        }
    return out


def strata(data):
    out = {}
    for protocol in ('kk', 'ku', 'uu'):
        snr = data[protocol]['snr']
        out[protocol] = [np.flatnonzero(snr == b) for b in BINS]
    return out


def draw_indices(groups, rng):
    return {
        protocol: np.concatenate([
            values[rng.integers(0, len(values), size=len(values))]
            for values in strata_list
        ]) for protocol, strata_list in groups.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--out', default=os.path.join(
        C.RESULTS_DIR, 'alignment_2x2_identity_ci.json'))
    args = ap.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    datasets = {seed: load_data(seed, args.base) for seed in seeds}
    groups = strata(datasets[seeds[0]])
    cell_names = list(evaluate_cells(datasets[seeds[0]], {
        p: np.arange(len(datasets[seeds[0]][p]['snr'])) for p in ('kk', 'ku', 'uu')
    }))

    observed_per_seed = {}
    for seed, data in datasets.items():
        indices = {p: np.arange(len(data[p]['snr'])) for p in ('kk', 'ku', 'uu')}
        observed_per_seed[str(seed)] = evaluate_cells(data, indices)
    observed_cells = {
        cell: {method: ms([observed_per_seed[str(seed)][cell][method]
                           for seed in seeds]) for method in METRICS}
        for cell in cell_names
    }
    mean_cells = {
        cell: {method: observed_cells[cell][method]['mean'] for method in METRICS}
        for cell in cell_names
    }
    observed_effects = effects(mean_cells)

    rng = np.random.default_rng(BOOT_SEED)
    cell_draws = {cell: {method: [] for method in METRICS} for cell in cell_names}
    effect_draws = {method: [] for method in METRICS}
    for replicate in range(args.n_boot):
        indices = draw_indices(groups, rng)
        per_seed_cells = [evaluate_cells(datasets[seed], indices) for seed in seeds]
        mean_draw = {
            cell: {
                method: float(np.mean([cells[cell][method] for cells in per_seed_cells]))
                for method in METRICS
            } for cell in cell_names
        }
        for cell in cell_names:
            for method in METRICS:
                cell_draws[cell][method].append(mean_draw[cell][method])
        draw_effects = effects(mean_draw)
        for method in METRICS:
            effect_draws[method].append(draw_effects[method])
        if (replicate + 1) % 100 == 0 or replicate + 1 == args.n_boot:
            print(f'bootstrap {replicate + 1}/{args.n_boot}', flush=True)

    cell_intervals = {
        cell: {
            method: [float(x) for x in np.percentile(cell_draws[cell][method], [2.5, 97.5])]
            for method in METRICS
        } for cell in cell_names
    }
    effect_intervals = {}
    for method in METRICS:
        effect_intervals[method] = {}
        for effect_name in observed_effects[method]:
            values = [row[effect_name] for row in effect_draws[method]]
            effect_intervals[method][effect_name] = {
                'estimate': observed_effects[method][effect_name],
                'ci95': [float(x) for x in np.percentile(values, [2.5, 97.5])],
            }
    payload = {
        'experiment': 'identity-certified paired mixture bootstrap for 2x2 alignment',
        'config': {
            'seeds': seeds, 'base': args.base, 'n_boot': args.n_boot,
            'bootstrap_seed': BOOT_SEED,
            'unit': 'whole mixtures stratified by protocol and true mixture SNR',
            'sharing': 'same mixtures in all four cells, training seeds and scorers',
            'identity_dumps': [args.base.format(seed) + '_identity_scores.npz'
                               for seed in seeds],
        },
        'observed_cells_wavg': observed_cells,
        'cell_bootstrap_ci95_wavg': cell_intervals,
        'observed_effects_wavg': observed_effects,
        'effect_bootstrap_ci95_wavg': effect_intervals,
        'per_seed_observed': observed_per_seed,
    }
    with open(args.out, 'w') as handle:
        json.dump(payload, handle, indent=1)
    print(json.dumps(effect_intervals['routed'], indent=1))
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
