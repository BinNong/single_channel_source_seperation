"""Aggregate the WCL Reviewer-2.4 temperature and Gray-bit experiments.

The sigma2=0.1 soft-SER arm reuses results/s2.  New arms live in
results/r24_temperature and results/r24_bit.  All five seeds are required
unless --allow_partial is explicitly supplied for diagnostics.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
SEEDS = [42, 43, 44, 45, 46]
CONFIGS = {
    'ser_s0.05': ('r24_temperature', 'r24_s0.05', 'ser', 0.05),
    'ser_s0.1': ('s2', 'ser', 'ser', 0.1),
    'ser_s0.2': ('r24_temperature', 'r24_s0.2', 'ser', 0.2),
    'ser_s0.5': ('r24_temperature', 'r24_s0.5', 'ser', 0.5),
    'ser_s1.0': ('r24_temperature', 'r24_s1.0', 'ser', 1.0),
    'ber_s0.1': ('r24_bit', 'ber', 'ber', 0.1),
    'sisdr_baseline': ('s2', 'sisdr', 'baseline', None),
    'mse_baseline': ('s2', 'mse', 'baseline', None),
}
EVAL_PREFIX = 'eval_slot_h64_l4_k13_bs16_lr0.001_'


def _mean_std(values):
    values = list(values)
    return {'mean': float(np.mean(values)), 'std': float(np.std(values)),
            'values': [float(v) for v in values]}


def _metrics(run):
    sep = run['separation']
    out = {
        'si_sdri': sep['si_sdri'],
        'ser': sep['ser_comp'],
        'ber': sep['ber_comp'],
        'count_acc': run['counting']['occupancy']['overall_acc'],
        'halluc_rate': sep['halluc_rate'],
        'per_k': {},
    }
    for k in (1, 2, 3):
        out['per_k'][str(k)] = {
            'ser': sep['per_k'][str(k)]['ser_comp'],
            'ber': sep['per_k'][str(k)]['ber_comp'],
        }
    return out


def load_runs(allow_partial: bool):
    runs, missing = {}, {}
    for config, (subdir, prefix, _loss_type, _sigma) in CONFIGS.items():
        runs[config] = {}
        missing[config] = []
        for seed in SEEDS:
            path = os.path.join(
                RES, subdir, f'{EVAL_PREFIX}{prefix}_s{seed}.json')
            if not os.path.exists(path):
                missing[config].append(seed)
                continue
            with open(path) as fh:
                runs[config][seed] = _metrics(json.load(fh))
        if missing[config] and not allow_partial:
            raise FileNotFoundError(
                f'{config} is incomplete; missing seeds {missing[config]}. '
                'Use --allow_partial only for diagnostic output.')
    return runs, missing


def summarize(runs, missing):
    out = {}
    for config, by_seed in runs.items():
        seeds = sorted(by_seed)
        if not seeds:
            continue
        summary = {
            'loss_type': CONFIGS[config][2],
            'sigma2': CONFIGS[config][3],
            'n_seeds': len(seeds),
            'seeds': seeds,
            'missing_seeds': missing[config],
        }
        for key in ('si_sdri', 'ser', 'ber', 'count_acc', 'halluc_rate'):
            summary[key] = _mean_std(by_seed[s][key] for s in seeds)
        summary['per_k'] = {}
        for k in (1, 2, 3):
            summary['per_k'][str(k)] = {
                metric: _mean_std(by_seed[s]['per_k'][str(k)][metric]
                                  for s in seeds)
                for metric in ('ser', 'ber')
            }
        out[config] = summary
    return out


def exact_signflip_p(differences):
    d = np.asarray(differences, dtype=float)
    observed = abs(d.mean())
    extreme = 0
    for signs in product((1, -1), repeat=len(d)):
        if abs(np.dot(signs, d) / len(d)) >= observed - 1e-15:
            extreme += 1
    return extreme / (2 ** len(d))


def paired_contrast(runs, candidate, reference, metric, k=None):
    seeds = sorted(set(runs[candidate]) & set(runs[reference]))
    if not seeds:
        return None
    differences = []
    for seed in seeds:
        if k is None:
            ref_value = runs[reference][seed][metric]
            cand_value = runs[candidate][seed][metric]
        else:
            ref_value = runs[reference][seed]['per_k'][str(k)][metric]
            cand_value = runs[candidate][seed]['per_k'][str(k)][metric]
        differences.append(ref_value - cand_value)
    return {
        'n_seeds': len(seeds),
        'seeds': seeds,
        'delta_mean': float(np.mean(differences)),
        'delta_std': float(np.std(differences)),
        'n_positive': int(np.sum(np.asarray(differences) > 0)),
        'exact_signflip_p': exact_signflip_p(differences),
        'per_seed': [float(v) for v in differences],
        'sign_convention': 'reference - candidate; positive favours candidate',
    }


def contrasts(runs):
    out = {}
    for candidate in CONFIGS:
        if candidate in ('ser_s0.1', 'sisdr_baseline', 'mse_baseline') \
                or candidate not in runs:
            continue
        for metric in ('ser', 'ber'):
            label = f'{candidate}_vs_ser_s0.1_{metric}'
            out[label] = {'overall': paired_contrast(
                runs, candidate, 'ser_s0.1', metric)}
            for k in (1, 2, 3):
                out[label][f'k{k}'] = paired_contrast(
                    runs, candidate, 'ser_s0.1', metric, k)
    for baseline in ('sisdr_baseline', 'mse_baseline'):
        for metric in ('ser', 'ber'):
            label = f'ber_s0.1_vs_{baseline}_{metric}'
            out[label] = {'overall': paired_contrast(
                runs, 'ber_s0.1', baseline, metric)}
            for k in (1, 2, 3):
                out[label][f'k{k}'] = paired_contrast(
                    runs, 'ber_s0.1', baseline, metric, k)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow_partial', action='store_true')
    parser.add_argument('--out', default=os.path.join(RES, 'r24_summary.json'))
    args = parser.parse_args()
    runs, missing = load_runs(args.allow_partial)
    payload = {
        'design': {
            'seeds': SEEDS,
            'configs': {name: {'loss_type': cfg[2], 'sigma2': cfg[3],
                               'results_dir': cfg[0]}
                        for name, cfg in CONFIGS.items()},
            'training': ('100 epochs, 2000 train / 400 validation mixtures, '
                         'batch 16, lambda_sep=1, lambda_mse=0, lambda_ser=1'),
            'allow_partial': args.allow_partial,
        },
        'summary': summarize(runs, missing),
        'contrasts': contrasts(runs),
    }
    with open(args.out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    for config, summary in payload['summary'].items():
        print(f"{config:10s} n={summary['n_seeds']} "
              f"SI-SDRi={summary['si_sdri']['mean']:+.3f} "
              f"SER={summary['ser']['mean']:.4f} "
              f"BER={summary['ber']['mean']:.4f} "
              f"missing={summary['missing_seeds']}")
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
