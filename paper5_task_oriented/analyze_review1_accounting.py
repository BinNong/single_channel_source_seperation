"""Source-detection, miss-penalised and power-group accounting for Review 1.

Existing per-run miss rates are exact on the fixed grid. Since every true
source has 256 symbols, the miss-penalised scores are recovered without
rerunning a model: matched_rate * matched_metric + miss_rate * 1. A missed
source therefore counts as 100% symbol and bit error. This is a conservative
accounting score, not a claim about a receiver that may still recover it.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
N_PER_CELL = 100
N_SNRS = 7


def _mean_std(values: list[float]) -> list[float]:
    return [float(np.mean(values)), float(np.std(values))]


def _miss_aware(block: dict, total_true: int) -> dict:
    miss_rate = float(block['miss_rate'])
    n_miss = int(round(miss_rate * total_true))
    n_matched = total_true - n_miss
    output = {
        'n_true_sources': total_true,
        'n_matched_sources': n_matched,
        'n_missed_sources': n_miss,
        'source_detection_probability': 1.0 - miss_rate,
        'hallucinated_slot_fraction': block['halluc_rate'],
        'ser_matched': block.get('ser_comp'),
        'ber_matched': block.get('ber_comp'),
        'miss_rate': miss_rate,
    }
    for metric in ('ser', 'ber'):
        matched = block.get(f'{metric}_comp')
        output[f'{metric}_miss_penalised'] = (
            (n_matched * matched + n_miss) / total_true
            if matched is not None else None)
    return output


def _config_name(path: str) -> str:
    name = os.path.basename(path)
    if '_ser_mse_' in name:
        return 'ser_mse'
    if '_sisdr_' in name:
        return 'sisdr'
    if '_mse_' in name:
        return 'mse'
    return 'ser'


def _load_runs(directory: str) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(directory, 'eval_*.json'))):
        if '_pureser_' in os.path.basename(path):
            continue
        with open(path) as fh:
            run = json.load(fh)
        name = os.path.basename(path)
        seed = int(name.rsplit('_s', 1)[1].split('.json')[0])
        sep = run['separation']
        record = {
            'path': os.path.relpath(path, HERE),
            'config': _config_name(path),
            'seed': seed,
            'arch': run['arch'],
            'checkpoint': run['checkpoint'],
            'si_sdri_db': sep['si_sdri'],
            'overall': _miss_aware(sep, 4200),
            'per_k': {str(k): _miss_aware(sep['per_k'][str(k)],
                                          N_PER_CELL * N_SNRS * k)
                      for k in (1, 2, 3)},
        }
        runs.append(record)
    return runs


def _summarise_runs(runs: list[dict]) -> dict:
    output = {}
    for key in sorted({(r['config'], r['arch']) for r in runs}):
        selected = [r for r in runs if (r['config'], r['arch']) == key]
        label = f'{key[1]}_{key[0]}'
        metrics = ('source_detection_probability', 'hallucinated_slot_fraction',
                   'ser_matched', 'ber_matched', 'ser_miss_penalised',
                   'ber_miss_penalised')
        output[label] = {
            'n_seeds': len(selected),
            'seeds': [r['seed'] for r in selected],
            'overall': {metric: _mean_std([r['overall'][metric] for r in selected])
                        for metric in metrics},
            'per_k': {str(k): {
                metric: _mean_std([r['per_k'][str(k)][metric] for r in selected])
                for metric in metrics
            } for k in (1, 2, 3)},
        }
    return output


def _power_groups() -> dict:
    path = os.path.join(RES, 'sir_sweep', 'sir_sweep_summary.json')
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        source = json.load(fh)
    output = {}
    for config, payload in source['configs'].items():
        output[config] = {'n_seeds': payload['n_seeds'], 'rows': {}}
        for sir, row in payload['rows'].items():
            strong_ser = row.get('ser_strong')
            weak_ser = row.get('ser_weak')
            strong_ber = row.get('ber_strong')
            weak_ber = row.get('ber_weak')
            output[config]['rows'][sir] = {
                'ser_strong': strong_ser,
                'ser_weak': weak_ser,
                'ber_strong': strong_ber,
                'ber_weak': weak_ber,
                'worst_group_ser': max(strong_ser, weak_ser) \
                    if strong_ser is not None else None,
                'worst_group_ber': max(strong_ber, weak_ber) \
                    if strong_ber is not None else None,
            }
    return output


def main() -> None:
    runs = _load_runs(os.path.join(RES, 's1_mismatch'))
    runs += _load_runs(os.path.join(RES, 's2'))
    with open(os.path.join(RES, 'ser', 'baseline_ser_comp.json')) as fh:
        baseline = json.load(fh)
    payload = {
        'design': {
            'test_seed': 99999,
            'n_per_cell': N_PER_CELL,
            'n_true_sources': 4200,
            'miss_penalty': ('Every missed true source contributes SER=BER=1. '
                             'This is conservative accounting, not a blind-receiver '
                             'performance estimate.'),
            'hallucinated_slot_fraction': ('unmatched selected slots divided by '
                                           'all selected slots'),
            'source_detection_probability': 'matched true sources / all true sources',
            'power_groups': ('Strong/weak labels follow the known mixing weights '
                             'in the fixed-K=2 SIR sweep (test seed 88888). '
                             'Worst group is max(strong-group, weak-group), not '
                             'a per-burst maximum.'),
        },
        'baseline': {
            'ser': baseline['overall'],
            'ber': baseline['overall_ber'],
            'per_k_ser': baseline['per_k'],
            'per_k_ber': baseline['per_k_ber'],
        },
        'summary': _summarise_runs(runs),
        'power_groups': _power_groups(),
        'per_seed': runs,
        'script_sha256': hashlib.sha256(
            open(__file__, 'rb').read()).hexdigest(),
    }
    out = os.path.join(RES, 'review1_source_accounting.json')
    with open(out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f'saved {out}')
    for label, row in payload['summary'].items():
        overall = row['overall']
        print(f"{label}: detect={overall['source_detection_probability'][0]:.4f}; "
              f"SER matched={overall['ser_matched'][0]:.4f}; "
              f"miss-penalised={overall['ser_miss_penalised'][0]:.4f}; "
              f"BER miss-penalised={overall['ber_miss_penalised'][0]:.4f}")


if __name__ == '__main__':
    main()
