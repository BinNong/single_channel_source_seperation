"""Per-unknown-class detection and mixture-clustered pooled inference.

All scores use the fully truth-anchored test dumps and the disjoint TA
reference pool. Per-class AUROC is pair-weighted over true mixture-SNR bins.
Prototype and Mahalanobis detection rates use the 95th percentile of their
known reference scores. Global pooled confidence intervals resample whole
mixtures within protocol/SNR strata, sharing every draw across training seeds
and scorers.

Usage:
  ../.venv_verify/bin/python eval_unknown_classes_ta.py
  ../.venv_verify/bin/python eval_unknown_classes_ta.py --n_boot 20 --out results/unknown_classes_ta_smoke.json
Output:
  results/unknown_classes_ta.json
  figures/fig_unknown_class_scores.pdf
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
from data_generator_extended import MOD_UNKNOWN
from ood_baselines import mahalanobis_scores, msp_scores
from ood_scores import compute_prototypes, energy_score, prototype_score
from ta_common import _vos

BINS = np.asarray(C.SNR_TEST_POINTS, dtype=np.float64)
BASE = 'openset_cse_h32_l4_bs16_lr0.001_alpha1.0_seed{}_best'
METHODS = ('energy', 'msp', 'odin', 'mahalanobis', 'prototype', 'vos')
GLOBAL_METHODS = METHODS + ('routed',)
CLASS_NAMES = ('64QAM', r'$\pi$/4-DQPSK', 'MSK', 'OFDM-QPSK')
BOOT_SEED = 20261213


def ms(values):
    v = np.asarray(values, dtype=np.float64)
    return {'mean': float(v.mean()), 'std': float(v.std()), 'n': int(v.size)}


def auroc_fast(known, unknown):
    known = np.asarray(known, dtype=np.float64).ravel()
    unknown = np.asarray(unknown, dtype=np.float64).ravel()
    nk, nu = len(known), len(unknown)
    ranks = rankdata(np.concatenate([known, unknown]), method='average')
    return float((ranks[nk:].sum() - nu * (nu + 1) / 2) / (nk * nu))


def weighted_auroc(known, unknown, known_snr, unknown_snr):
    num, den = 0.0, 0.0
    per_bin = {}
    for b in BINS:
        mk, mu = known_snr == b, unknown_snr == b
        if mk.sum() < 5 or mu.sum() < 5:
            continue
        value = auroc_fast(known[mk], unknown[mu])
        weight = int(mk.sum()) * int(mu.sum())
        num += weight * value
        den += weight
        per_bin[str(int(b))] = {
            'auroc': value, 'n_known': int(mk.sum()),
            'n_unknown': int(mu.sum()),
        }
    return {'value': num / den, 'per_bin': per_bin}


def load_seed(seed):
    base = BASE.format(seed)
    d = np.load(os.path.join(C.RESULTS_DIR, base + '_ood_scores_ta.npz'))
    ref = np.load(os.path.join(C.RESULTS_DIR, base + '_refpool_ta.npz'))
    od = np.load(os.path.join(
        C.RESULTS_DIR, base + '_odin_eps0.005_T1000_ta.npz'))
    ref_emb, ref_mods = ref['ref_emb'], ref['ref_mods']
    prototypes = compute_prototypes(ref_emb, ref_mods, C.NUM_KNOWN_CLASSES)
    known = {
        'energy': energy_score(d['known_logits']),
        'msp': msp_scores(d['known_logits']),
        'odin': od['odin_score_known'].astype(np.float64),
        'mahalanobis': mahalanobis_scores(
            ref_emb, ref_mods, d['known_emb'], C.NUM_KNOWN_CLASSES, shrink=0.1),
        'prototype': prototype_score(d['known_emb'], prototypes),
        'vos': _vos(d['known_emb'], prototypes),
    }
    unknown = {
        'energy': energy_score(d['unknown_logits']),
        'msp': msp_scores(d['unknown_logits']),
        'odin': od['odin_score_unknown'].astype(np.float64),
        'mahalanobis': mahalanobis_scores(
            ref_emb, ref_mods, d['unknown_emb'], C.NUM_KNOWN_CLASSES, shrink=0.1),
        'prototype': prototype_score(d['unknown_emb'], prototypes),
        'vos': _vos(d['unknown_emb'], prototypes),
    }
    thresholds = {
        'prototype': float(np.percentile(
            prototype_score(ref_emb, prototypes), 95)),
        'mahalanobis': float(np.percentile(
            mahalanobis_scores(ref_emb, ref_mods, ref_emb,
                               C.NUM_KNOWN_CLASSES, shrink=0.1), 95)),
    }
    return {
        'known': known, 'unknown': unknown, 'thresholds': thresholds,
        'known_snr': d['known_snr'].astype(np.float64),
        'unknown_snr': d['unknown_snr'].astype(np.float64),
        'known_mods': d['known_mods'], 'unknown_mods': d['unknown_mods'],
    }


def per_class_metrics(data):
    out = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        mod_index = class_index + C.NUM_KNOWN_CLASSES
        mask = data['unknown_mods'] == mod_index
        if mask.sum() != 672:
            raise AssertionError(f'{class_name}: expected 672 sources, got {mask.sum()}')
        row = {}
        for method in METHODS:
            known = data['known'][method]
            unknown = data['unknown'][method][mask]
            unknown_snr = data['unknown_snr'][mask]
            weighted = weighted_auroc(
                known, unknown, data['known_snr'], unknown_snr)
            row[method] = {
                'weighted_auroc': weighted['value'],
                'pooled_auroc': auroc_fast(known, unknown),
                'per_bin': weighted['per_bin'],
                'detection_at_reference_95': (
                    float((unknown > data['thresholds'][method]).mean())
                    if method in data['thresholds'] else None),
                'detection_per_snr': ({
                    str(int(b)): float((unknown[unknown_snr == b] >
                                        data['thresholds'][method]).mean())
                    for b in BINS
                } if method in data['thresholds'] else None),
            }
        out[class_name] = row
    return out


def global_observed(data):
    out = {}
    for method in GLOBAL_METHODS:
        if method == 'routed':
            known = np.where(data['known_snr'] <= 0,
                             data['known']['energy'], data['known']['prototype'])
            unknown = np.where(data['unknown_snr'] <= 0,
                               data['unknown']['energy'], data['unknown']['prototype'])
        else:
            known, unknown = data['known'][method], data['unknown'][method]
        out[method] = {
            'pooled': auroc_fast(known, unknown),
            'weighted': weighted_auroc(
                known, unknown, data['known_snr'], data['unknown_snr'])['value'],
        }
    return out


def bootstrap_strata(data):
    known_snr, unknown_snr = data['known_snr'], data['unknown_snr']
    n_kk = len(known_snr) // 2
    n_ku = 1344
    n_uu = (len(unknown_snr) - n_ku) // 2
    if (n_kk, n_uu) != (1344, 672):
        raise AssertionError('unexpected standard-dump dimensions')

    known_strata = []
    for b in BINS:
        groups = np.flatnonzero(known_snr[:n_kk] == b)
        known_strata.append([np.asarray([g, n_kk + g]) for g in groups])

    unknown_group_snr = unknown_snr[n_ku:n_ku + n_uu]
    unknown_strata = []
    for protocol in ('ku', 'uu'):
        for b in BINS:
            if protocol == 'ku':
                rows = [np.asarray([i]) for i in range(n_ku)
                        if unknown_snr[i] == b]
            else:
                groups = np.flatnonzero(unknown_group_snr == b)
                rows = [np.asarray([n_ku + g, n_ku + n_uu + g]) for g in groups]
            unknown_strata.append(rows)
    return known_strata, unknown_strata


def cluster_bootstrap(datasets, n_boot):
    known_strata, unknown_strata = bootstrap_strata(datasets[42])
    rng = np.random.default_rng(BOOT_SEED)
    seeds = sorted(datasets)
    draws = {method: [] for method in GLOBAL_METHODS}
    class_draws = {class_name: {method: [] for method in METHODS}
                   for class_name in CLASS_NAMES}
    start = time.time()
    for replicate in range(n_boot):
        known_parts, unknown_parts = [], []
        for rows in known_strata:
            chosen = rng.integers(0, len(rows), size=len(rows))
            known_parts.append(np.concatenate([rows[i] for i in chosen]))
        for rows in unknown_strata:
            chosen = rng.integers(0, len(rows), size=len(rows))
            unknown_parts.append(np.concatenate([rows[i] for i in chosen]))
        known_idx = np.concatenate(known_parts)
        unknown_idx = np.concatenate(unknown_parts)
        per_method_seed = {method: [] for method in GLOBAL_METHODS}
        for seed in seeds:
            data = datasets[seed]
            for method in GLOBAL_METHODS:
                if method == 'routed':
                    known = np.where(data['known_snr'][known_idx] <= 0,
                                     data['known']['energy'][known_idx],
                                     data['known']['prototype'][known_idx])
                    unknown = np.where(data['unknown_snr'][unknown_idx] <= 0,
                                       data['unknown']['energy'][unknown_idx],
                                       data['unknown']['prototype'][unknown_idx])
                else:
                    known = data['known'][method][known_idx]
                    unknown = data['unknown'][method][unknown_idx]
                per_method_seed[method].append(auroc_fast(known, unknown))
        for method in GLOBAL_METHODS:
            draws[method].append(float(np.mean(per_method_seed[method])))
        for class_index, class_name in enumerate(CLASS_NAMES):
            mod_index = class_index + C.NUM_KNOWN_CLASSES
            for method in METHODS:
                per_seed_weighted = []
                for seed in seeds:
                    data = datasets[seed]
                    num, den = 0.0, 0.0
                    for bin_index in range(len(BINS)):
                        known_bin = known_parts[bin_index]
                        unknown_bin = np.concatenate([
                            unknown_parts[bin_index],
                            unknown_parts[len(BINS) + bin_index],
                        ])
                        unknown_bin = unknown_bin[
                            data['unknown_mods'][unknown_bin] == mod_index]
                        if len(known_bin) < 5 or len(unknown_bin) < 5:
                            continue
                        value = auroc_fast(data['known'][method][known_bin],
                                           data['unknown'][method][unknown_bin])
                        weight = len(known_bin) * len(unknown_bin)
                        num += weight * value
                        den += weight
                    per_seed_weighted.append(num / den)
                class_draws[class_name][method].append(
                    float(np.mean(per_seed_weighted)))
        if (replicate + 1) % 100 == 0 or replicate + 1 == n_boot:
            print(f'  bootstrap {replicate + 1}/{n_boot}, '
                  f'{time.time() - start:.1f} s', flush=True)
    draws = {method: np.asarray(values) for method, values in draws.items()}
    intervals = {
        method: {'ci95': [float(x) for x in np.percentile(values, [2.5, 97.5])],
                 'n_boot': n_boot}
        for method, values in draws.items()
    }
    contrasts = {}
    for name, a, b in (
        ('prototype_minus_energy', 'prototype', 'energy'),
        ('prototype_minus_msp', 'prototype', 'msp'),
        ('mahalanobis_minus_prototype', 'mahalanobis', 'prototype'),
    ):
        difference = draws[a] - draws[b]
        contrasts[name] = {
            'ci95': [float(x) for x in np.percentile(difference, [2.5, 97.5])],
            'probability_difference_gt_0': float((difference > 0).mean()),
        }
    class_intervals = {
        class_name: {
            method: {'ci95': [float(x) for x in np.percentile(values, [2.5, 97.5])],
                     'n_boot': n_boot}
            for method, values in class_draws[class_name].items()
        } for class_name in CLASS_NAMES
    }
    return {'pooled_auroc': intervals, 'paired_contrasts': contrasts,
            'per_class_weighted_auroc': class_intervals,
            'unit': 'whole mixtures, stratified by protocol and true mixture SNR',
            'shared_indices': 'across training seeds and scorers',
            'seed': BOOT_SEED}


def aggregate(per_seed):
    methods = {}
    for method in GLOBAL_METHODS:
        methods[method] = {
            key: ms([row['global'][method][key] for row in per_seed.values()])
            for key in ('pooled', 'weighted')
        }
    classes = {}
    for class_name in CLASS_NAMES:
        classes[class_name] = {}
        for method in METHODS:
            classes[class_name][method] = {}
            for key in ('weighted_auroc', 'pooled_auroc',
                        'detection_at_reference_95'):
                values = [row['per_class'][class_name][method][key]
                          for row in per_seed.values()]
                if values[0] is not None:
                    classes[class_name][method][key] = ms(values)
    return {'global': methods, 'per_class': classes}


def make_figure(data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    colors = ('#0072B2', '#D55E00', '#009E73', '#CC79A7')
    for ax, method, xlabel in zip(
        axes, ('prototype', 'energy'),
        ('Prototype distance (higher = more OOD)',
         'Energy score (higher = more OOD)'),
    ):
        known = data['known'][method]
        unknown = data['unknown'][method]
        lo, hi = np.percentile(np.concatenate([known, unknown]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(known, bins=bins, density=True, histtype='stepfilled',
                color='0.75', alpha=0.6, label='Known (kk)')
        for class_index, (class_name, color) in enumerate(zip(CLASS_NAMES, colors)):
            mask = data['unknown_mods'] == class_index + C.NUM_KNOWN_CLASSES
            ax.hist(unknown[mask], bins=bins, density=True, histtype='step',
                    linewidth=1.35, color=color, label=class_name)
        if method == 'prototype':
            ax.axvline(data['thresholds']['prototype'], color='black',
                       linestyle='--', linewidth=1.0, label='Reference 95% threshold')
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel('Density', fontsize=9)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--out', default=os.path.join(C.RESULTS_DIR,
                                                  'unknown_classes_ta.json'))
    ap.add_argument('--figure', default=os.path.join(
        C.ROOT_DIR, 'figures', 'fig_unknown_class_scores.pdf'))
    ap.add_argument('--skip_bootstrap', action='store_true')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    datasets = {}
    per_seed = {}
    for seed in seeds:
        data = load_seed(seed)
        datasets[seed] = data
        per_seed[str(seed)] = {
            'global': global_observed(data),
            'per_class': per_class_metrics(data),
            'thresholds': data['thresholds'],
        }
        print(f'seed {seed}: ' + ' '.join(
            f'{m}={per_seed[str(seed)]["global"][m]["pooled"]:.4f}'
            for m in ('energy', 'mahalanobis', 'prototype')), flush=True)

    payload = {
        'experiment': 'per-unknown-class detection and pooled mixture-clustered inference',
        'config': {
            'seeds': seeds, 'test_seed': 99999, 'reference_seed': 88888,
            'unknown_class_source_counts': dict(zip(CLASS_NAMES, [672] * 4)),
            'unknown_class_sources_per_snr': dict(zip(CLASS_NAMES, [96] * 4)),
            'known_sources_per_snr': 384,
            'threshold': '95th percentile of disjoint known reference scores',
            'detection_available_for': list(datasets[seeds[0]]['thresholds']),
        },
        'per_seed': per_seed,
        'across_seeds': aggregate(per_seed),
        'sample_accounting': {
            'known_modulation_counts_per_snr': [
                int(((datasets[seeds[0]]['known_mods'] == k) &
                     (datasets[seeds[0]]['known_snr'] == BINS[0])).sum())
                for k in range(C.NUM_KNOWN_CLASSES)
            ],
            'unknown_modulation_counts_total': [
                int((datasets[seeds[0]]['unknown_mods'] == k).sum())
                for k in range(C.NUM_KNOWN_CLASSES, C.NUM_ALL_MODS)
            ],
            'filtering': 'none; constructor floor division determines actual counts',
        },
    }
    if not args.skip_bootstrap:
        if seeds != [42, 43, 44, 45, 46]:
            raise ValueError('standard cluster bootstrap requires all five baseline seeds')
        payload['statistical_inference'] = cluster_bootstrap(datasets, args.n_boot)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=1)
    make_figure(datasets[seeds[0]], args.figure)
    print(f'Saved {args.out}\nSaved {args.figure}', flush=True)


if __name__ == '__main__':
    main()
