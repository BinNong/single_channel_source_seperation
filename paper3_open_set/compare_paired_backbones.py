"""Paired strong-vs-baseline contrast on identical mixtures and seeds 42--44.

Resamples each mixture once and reuses those indices for both backbones and all
three training seeds, preserving test-mixture and seed dependence.

Usage:
  ../.venv_verify/bin/python compare_paired_backbones.py
Output:
  results/paired_backbone_contrast.json
"""

import json
import os

import numpy as np

from ta_common import METHODS6, ms

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
SEEDS = (42, 43, 44)
N_BOOT = 5000
RNG_SEED = 20261221


def wins(known, unknown):
    delta = unknown - known
    return (delta > 0).astype(float) + 0.5 * (delta == 0)


def main():
    rng = np.random.default_rng(RNG_SEED)
    per_method = {}
    for method in METHODS6:
        baseline, strong = [], []
        for seed in SEEDS:
            with np.load(os.path.join(
                    RESULTS, f'paired_same_mixture_seed{seed}.npz')) as d:
                baseline.append(wins(d[f'known_{method}'], d[f'unknown_{method}']))
            with np.load(os.path.join(
                    RESULTS, f'paired_same_mixture_strong_h64_l6_seed{seed}.npz')) as d:
                strong.append(wins(d[f'known_{method}'], d[f'unknown_{method}']))
        baseline, strong = np.asarray(baseline), np.asarray(strong)
        assert baseline.shape == strong.shape
        per_method[method] = {
            'baseline': ms(baseline.mean(axis=1)),
            'strong': ms(strong.mean(axis=1)),
            'strong_minus_baseline_per_seed': ms(
                (strong - baseline).mean(axis=1)),
        }
        n = baseline.shape[1]
        indices = rng.integers(0, n, size=(N_BOOT, n))
        draw = (strong[:, indices] - baseline[:, indices]).mean(axis=(0, 2))
        per_method[method]['strong_minus_baseline_boot'] = {
            'observed': float((strong - baseline).mean()),
            'ci95': np.percentile(draw, [2.5, 97.5]).tolist(),
            'n_boot': N_BOOT,
        }

    out = {
        'experiment': 'strong h64/l6 minus baseline paired same-mixture contrast',
        'seeds': list(SEEDS),
        'inference': 'common mixture bootstrap shared by both backbones and all seeds',
        'per_method': per_method,
    }
    path = os.path.join(RESULTS, 'paired_backbone_contrast.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    for method, values in per_method.items():
        print(method, values['strong_minus_baseline_boot'])
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
