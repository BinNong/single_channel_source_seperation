"""Compare 69K/bs16, 69K/bs8 and 364K/bs8 on identical seeds and mixtures."""

from __future__ import annotations

import json
import os

import numpy as np

from ta_common import METHODS6, ms

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
SEEDS = (42, 43, 44)
N_BOOT = 5000
RNG_SEED = 20261221
MODELS = {
    'baseline_69k_bs16': {
        'protocol': 'protocol_split_ta.json',
        'paired': 'paired_same_mixture_seed{seed}.npz',
    },
    'baseline_69k_bs8': {
        'protocol': 'protocol_split_ta_baseline_bs8.json',
        'paired': 'paired_same_mixture_baseline_bs8_seed{seed}.npz',
    },
    'strong_364k_bs8': {
        'protocol': 'protocol_split_ta_strong_h64_l6.json',
        'paired': 'paired_same_mixture_strong_h64_l6_seed{seed}.npz',
    },
}


def wins(known, unknown):
    delta = unknown - known
    return (delta > 0).astype(float) + 0.5 * (delta == 0)


def paired_values(model, method):
    values = []
    for seed in SEEDS:
        with np.load(os.path.join(RESULTS, MODELS[model]['paired'].format(seed=seed))) as d:
            values.append(wins(d[f'known_{method}'], d[f'unknown_{method}']))
    return np.asarray(values)


def protocol_summary():
    sep_quality = json.load(open(os.path.join(RESULTS, 'sep_quality.json')))
    out = {}
    for model, config in MODELS.items():
        protocol = json.load(open(os.path.join(RESULTS, config['protocol'])))
        rows = [protocol['per_seed'][str(seed)] for seed in SEEDS]
        out[model] = {
            'closed_set_accuracy': ms([row['cls_acc_ta'] for row in rows]),
            'routed_weighted_auroc': ms([
                row['comparisons']['combined']['wavg']['routed'] for row in rows]),
            'prototype_weighted_auroc': ms([
                row['comparisons']['combined']['wavg']['prototype'] for row in rows]),
            'paired_prototype': ms(paired_values(model, 'prototype').mean(axis=1)),
        }
        if model == 'baseline_69k_bs16':
            for protocol_name in ('kk', 'ku', 'uu'):
                values = []
                for seed in SEEDS:
                    row = sep_quality['per_seed'][str(seed)]
                    if protocol_name == 'kk':
                        values.append(row['kk_pooled_si_sdr'])
                    elif protocol_name == 'ku':
                        quality = row['pooled_per_protocol']['ku']
                        values.append((quality['known'] + quality['unknown']) / 2)
                    else:
                        values.append(row['pooled_per_protocol']['uu']['unknown'])
                out[model][f'{protocol_name}_si_sdr_db'] = ms(values)
        else:
            for protocol_name in ('kk', 'ku', 'uu'):
                out[model][f'{protocol_name}_si_sdr_db'] = ms([
                    row['si_sdr_db'][f'{protocol_name}_all'] for row in rows])
    return out


def contrast(left, right):
    out = {}
    rng = np.random.default_rng(RNG_SEED)
    for method in METHODS6:
        a, b = paired_values(left, method), paired_values(right, method)
        n = a.shape[1]
        indices = rng.integers(0, n, size=(N_BOOT, n))
        draw = (a[:, indices] - b[:, indices]).mean(axis=(0, 2))
        out[method] = {
            'left': ms(a.mean(axis=1)), 'right': ms(b.mean(axis=1)),
            'left_minus_right': ms((a - b).mean(axis=1)),
            'left_minus_right_boot': {
                'observed': float((a - b).mean()),
                'ci95': np.percentile(draw, [2.5, 97.5]).tolist(),
                'n_boot': N_BOOT,
            },
        }
    return out


def main():
    payload = {
        'experiment': 'architecture and batch-size controls on seeds 42--44',
        'seeds': list(SEEDS),
        'models': protocol_summary(),
        'contrasts': {
            'strong_bs8_minus_baseline_bs8': contrast(
                'strong_364k_bs8', 'baseline_69k_bs8'),
            'baseline_bs8_minus_baseline_bs16': contrast(
                'baseline_69k_bs8', 'baseline_69k_bs16'),
        },
        'inference': 'common whole-mixture bootstrap shared by models and seeds',
    }
    path = os.path.join(RESULTS, 'batch_size_controls.json')
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=1)
    print(json.dumps(payload['models'], indent=1))
    print('Strong-bs8 minus baseline-bs8 paired prototype:',
          payload['contrasts']['strong_bs8_minus_baseline_bs8']['prototype'][
              'left_minus_right_boot'])
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
