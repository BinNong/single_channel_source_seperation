"""Aggregate Review-1 ten-training-seed primary comparisons.

Seeds 42-46 reuse the frozen results; seeds 47-51 are independent new
training runs. Test mixtures remain fixed at seed 99999 and are not counted
as independent training replications. Raw effects are probabilities;
percentage-point conversion happens only in presentation code.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import product

import numpy as np
from scipy.stats import norm, t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
SEEDS = list(range(42, 52))
CONFIGS = {
    'sisdr': ('s2', 'sisdr'),
    'mse': ('s2', 'mse'),
    'ser': ('s2', 'ser'),
    'ser_mse': ('s2', 'ser_mse'),
    'ser_s0.5': ('r24_temperature', 'r24_s0.5'),
    'ber_s0.1': ('r24_bit', 'ber'),
}
PREFIX = 'eval_slot_h64_l4_k13_bs16_lr0.001_'
CONTRASTS = {
    'c_vs_a': ('ser', 'sisdr', 'main_pooled'),
    'c_vs_b': ('ser', 'mse', 'main_pooled'),
    'd_vs_a': ('ser_mse', 'sisdr', 'main_pooled'),
    'd_vs_b': ('ser_mse', 'mse', 'main_pooled'),
    'temperature0.5_vs_0.1': ('ser_s0.5', 'ser', 'r24_secondary'),
    'graybit_vs_symbol': ('ber_s0.1', 'ser', 'r24_secondary'),
    'graybit_vs_mse': ('ber_s0.1', 'mse', 'r24_secondary'),
}


def _mean_std(values) -> dict:
    values = [float(v) for v in values]
    return {'mean': float(np.mean(values)), 'std': float(np.std(values)),
            'values': values}


def _source_block(sep: dict, total_true: int) -> dict:
    miss = float(sep['miss_rate'])
    return {
        'ser_matched': sep['ser_comp'],
        'ber_matched': sep['ber_comp'],
        'ser_miss_penalised': (1 - miss) * sep['ser_comp'] + miss,
        'ber_miss_penalised': (1 - miss) * sep['ber_comp'] + miss,
        'source_detection_probability': 1 - miss,
        'hallucinated_slot_fraction': sep['halluc_rate'],
    }


def _metrics(run: dict) -> dict:
    sep = run['separation']
    return {
        'si_sdri': sep['si_sdri'],
        'count_acc': run['counting']['occupancy']['overall_acc'],
        **_source_block(sep, 4200),
        'per_k': {str(k): _source_block(sep['per_k'][str(k)], 700 * k)
                  for k in (1, 2, 3)},
    }


def load_runs(allow_partial: bool):
    runs, missing = {}, {}
    for config, (old_dir, prefix) in CONFIGS.items():
        runs[config], missing[config] = {}, []
        for seed in SEEDS:
            directory = old_dir if seed <= 46 else 'review1_10seed'
            path = os.path.join(RES, directory, f'{PREFIX}{prefix}_s{seed}.json')
            if not os.path.exists(path):
                missing[config].append(seed)
                continue
            with open(path) as fh:
                runs[config][seed] = _metrics(json.load(fh))
        if missing[config] and not allow_partial:
            raise FileNotFoundError(
                f'{config} is incomplete: missing seeds {missing[config]}. '
                'Use --allow_partial for diagnostics only.')
    return runs, missing


def summarize(runs: dict, missing: dict) -> dict:
    output = {}
    for config, by_seed in runs.items():
        if not by_seed:
            continue
        output[config] = {
            'n_seeds': len(by_seed),
            'seeds': sorted(by_seed),
            'missing_seeds': missing[config],
            'si_sdri_db': _mean_std([by_seed[s]['si_sdri'] for s in by_seed]),
            'count_acc': _mean_std([by_seed[s]['count_acc'] for s in by_seed]),
            'overall': {
                key: _mean_std([by_seed[s][key] for s in by_seed])
                for key in ('ser_matched', 'ber_matched', 'ser_miss_penalised',
                            'ber_miss_penalised', 'source_detection_probability',
                            'hallucinated_slot_fraction')
            },
            'per_k': {str(k): {
                key: _mean_std([by_seed[s]['per_k'][str(k)][key] for s in by_seed])
                for key in ('ser_matched', 'ber_matched', 'ser_miss_penalised',
                            'ber_miss_penalised', 'source_detection_probability',
                            'hallucinated_slot_fraction')
            } for k in (1, 2, 3)},
        }
    return output


def exact_signflip_p(differences: list[float]) -> float:
    d = np.asarray(differences, dtype=float)
    observed = abs(d.mean())
    extreme = sum(abs(np.dot(signs, d) / len(d)) >= observed - 1e-15
                  for signs in product((1, -1), repeat=len(d)))
    return extreme / (2 ** len(d))


def paired_contrast(runs: dict, candidate: str, reference: str,
                    metric: str, k: int | None) -> dict | None:
    seeds = sorted(set(runs[candidate]) & set(runs[reference]))
    if not seeds:
        return None
    ref_values, candidate_values, differences = [], [], []
    for seed in seeds:
        ref = runs[reference][seed]
        cand = runs[candidate][seed]
        if k is not None:
            ref, cand = ref['per_k'][str(k)], cand['per_k'][str(k)]
        ref_values.append(float(ref[metric]))
        candidate_values.append(float(cand[metric]))
        differences.append(float(ref[metric] - cand[metric]))
    d = np.asarray(differences)
    n = len(d)
    mean = float(d.mean())
    std = float(d.std())
    result = {
        'n_seeds': n,
        'seeds': seeds,
        'reference_values': ref_values,
        'candidate_values': candidate_values,
        'differences': d.tolist(),
        'delta_mean': mean,
        'delta_std': std,
        'n_positive': int(np.sum(d > 0)),
        'n_negative': int(np.sum(d < 0)),
        'exact_signflip_p': exact_signflip_p(differences),
        'sign_convention': 'reference - candidate; positive favours candidate',
    }
    if n >= 2:
        rng = np.random.default_rng(20261225)
        samples = d[rng.integers(0, n, size=(10000, n))].mean(axis=1)
        result['seed_bootstrap_ci95'] = [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ]
        half_width = float(student_t.ppf(0.975, n - 1) * d.std(ddof=1)
                           / np.sqrt(n))
        result['student_t_ci95'] = [mean - half_width, mean + half_width]
        result['mde80_normal_approx'] = float(
            (norm.ppf(0.975) + norm.ppf(0.8)) * d.std(ddof=1) / np.sqrt(n))
    return result


def build_contrasts(runs: dict) -> dict:
    output = {}
    for label, (candidate, reference, family) in CONTRASTS.items():
        if candidate not in runs or reference not in runs:
            continue
        for metric in ('ser_matched', 'ber_matched'):
            for k in (None, 1, 2, 3):
                key = f'{label}__{metric}__' + ('pooled' if k is None else f'k{k}')
                result = paired_contrast(runs, candidate, reference, metric, k)
                if result is not None:
                    result['family'] = family if k is None else 'per_k_secondary'
                    result['metric'] = metric
                    result['k'] = k
                    result['candidate'] = candidate
                    result['reference'] = reference
                    output[key] = result
    primary = [(key, value['exact_signflip_p']) for key, value in output.items()
               if value['family'] == 'main_pooled']
    primary.sort(key=lambda item: item[1])
    running = 0.0
    for rank, (key, p) in enumerate(primary):
        running = max(running, min(1.0, (len(primary) - rank) * p))
        output[key]['holm_p_main_pooled'] = running
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow_partial', action='store_true')
    parser.add_argument('--out', default=os.path.join(
        RES, 'review1_10seed_summary.json'))
    args = parser.parse_args()
    runs, missing = load_runs(args.allow_partial)
    payload = {
        'design': {
            'training_seeds': SEEDS,
            'existing_seeds': [42, 43, 44, 45, 46],
            'new_seeds': [47, 48, 49, 50, 51],
            'test_seed': 99999,
            'n_per_cell': 100,
            'test_mixtures_reused_across_training_seeds': True,
            'independent_unit': 'training seed, not test symbol or test cell',
            'primary_family': ('four main pooled contrasts x SER/BER; '
                               'Holm correction over 8 tests'),
            'confidence_intervals': ('paired training-seed bootstrap (10000 draws) '
                                     'and Student-t sensitivity interval'),
            'mde80': ('Observed-SD normal approximation at 80% power and '
                      'two-sided alpha=0.05; post-hoc precision diagnostic, '
                      'not a prospective power guarantee'),
            'partial_output': args.allow_partial,
        },
        'summary': summarize(runs, missing),
        'contrasts': build_contrasts(runs),
        'raw_runs': runs,
    }
    with open(args.out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f'saved {args.out}')
    for key, value in payload['contrasts'].items():
        if value['family'] == 'main_pooled':
            print(f"{key}: {100 * value['delta_mean']:+.4f} pp; "
                  f"CI={100 * np.asarray(value['student_t_ci95'])}; "
                  f"p={value['exact_signflip_p']:.6g}; "
                  f"Holm={value['holm_p_main_pooled']:.6g}")


if __name__ == '__main__':
    main()
