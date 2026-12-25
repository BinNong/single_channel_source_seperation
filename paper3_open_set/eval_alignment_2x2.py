"""
Paper 3 — Full 2x2 label-alignment ablation (Electronics revision).

Factors
-------
SNR alignment: corrected tile-wise known SNR labels vs the original
repeat-wise mismatch. PIT anchoring: truth-anchored source membership vs the
original slot-anchored membership. All four cells use the SAME frozen TA
reference pool (seed 88888) for Mahalanobis/prototype/VOS fitting, so scorer
fitting cannot confound the alignment effects.

The two content/pool variants already exist on disk and require no model
inference:
  *_ood_scores_ta.npz : truth-anchored membership (PIT correct)
  *_ood_scores.npz    : slot-anchored membership (PIT incorrect), tile SNR
The incorrect-SNR cells only replace known_snr by np.repeat(snr_kk, 2);
unknown_snr is unchanged, matching the original failure mechanism.

Outputs per cell and scorer: per-SNR pair-weighted AUROC, pooled AUROC,
seed means/stds, and factorial main/interaction effects. The original
archived pipeline additionally changed reference fitting and is therefore
reported separately elsewhere, not mixed into this controlled 2x2.

Usage:
  ../.venv_verify/bin/python eval_alignment_2x2.py
Output:
  results/alignment_2x2.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import revision2_tables as r2

OUT = os.path.join(r2.RESULTS, 'alignment_2x2.json')
CELLS = {
    'snr_correct_pit_correct': (True, True),
    'snr_correct_pit_incorrect': (True, False),
    'snr_incorrect_pit_correct': (False, True),
    'snr_incorrect_pit_incorrect': (False, False),
}
METRICS = r2.METHODS + ['routed', 'oracle']


def mean_std(values):
    x = np.asarray(values, dtype=np.float64)
    return {'mean': float(x.mean()), 'std': float(x.std()),
            'n_seeds': int(x.size)}


def main():
    r2.REFPOOL_SUFFIX = '_ta'
    per_cell = {name: {} for name in CELLS}
    per_protocol = {
        name: {'ku_only': {}, 'uu_only': {}} for name in CELLS
    }
    sanity = {}

    for seed in r2.SEEDS:
        runs = {}
        for pit_correct in (True, False):
            r2.DUMP_SUFFIX = '_ta' if pit_correct else ''
            scores, k_snr, u_snr, extras = r2.load_run(seed, fit='refpool')
            runs[pit_correct] = (scores, k_snr, u_snr, extras)
        sanity[str(seed)] = {
            'known_snr_equal_before_factor': bool(np.array_equal(
                runs[True][1], runs[False][1])),
            'unknown_snr_multiset_equal': bool(np.array_equal(
                np.sort(runs[True][2]), np.sort(runs[False][2]))),
            'reference_fit': 'same TA refpool in every cell',
        }
        assert sanity[str(seed)]['known_snr_equal_before_factor']
        assert sanity[str(seed)]['unknown_snr_multiset_equal']

        for name, (snr_correct, pit_correct) in CELLS.items():
            scores, k_snr, u_snr, extras = runs[pit_correct]
            if not snr_correct:
                k_snr = np.repeat(extras['snr_kk'], 2).astype(np.float64)
            per_cell[name][str(seed)] = r2.eval_master(scores, k_snr, u_snr)
            n_ku = len(u_snr) // 2
            for protocol, sl in (
                    ('ku_only', slice(0, n_ku)),
                    ('uu_only', slice(n_ku, None))):
                protocol_scores = {
                    m: (scores[m][0], scores[m][1][sl]) for m in r2.METHODS
                }
                per_protocol[name][protocol][str(seed)] = r2.eval_master(
                    protocol_scores, k_snr, u_snr[sl])
            print(f"seed {seed} {name}: "
                  f"routed={per_cell[name][str(seed)]['wavg']['routed']:.4f} "
                  f"prototype={per_cell[name][str(seed)]['wavg']['prototype']:.4f}")

    across = {}
    for name in CELLS:
        rows = list(per_cell[name].values())
        across[name] = {
            'wavg': {m: mean_std([r['wavg'][m] for r in rows])
                     for m in METRICS},
            'pooled': {m: mean_std([r['pooled'][m] for r in rows])
                       for m in r2.METHODS},
        }

    effects = {}
    for m in METRICS:
        a = across['snr_correct_pit_correct']['wavg'][m]['mean']
        b = across['snr_correct_pit_incorrect']['wavg'][m]['mean']
        c = across['snr_incorrect_pit_correct']['wavg'][m]['mean']
        d = across['snr_incorrect_pit_incorrect']['wavg'][m]['mean']
        effects[m] = {
            'snr_mismatch_main_effect': float((c + d) / 2 - (a + b) / 2),
            'pit_misanchor_main_effect': float((b + d) / 2 - (a + c) / 2),
            'interaction': float(d - c - b + a),
            'snr_effect_pit_correct': float(c - a),
            'snr_effect_pit_incorrect': float(d - b),
            'pit_effect_snr_correct': float(b - a),
            'pit_effect_snr_incorrect': float(d - c),
        }

    protocol_across = {}
    protocol_effects = {}
    for protocol in ('ku_only', 'uu_only'):
        protocol_across[protocol] = {}
        for name in CELLS:
            rows = list(per_protocol[name][protocol].values())
            protocol_across[protocol][name] = {
                'wavg': {m: mean_std([r['wavg'][m] for r in rows])
                         for m in METRICS},
                'pooled': {m: mean_std([r['pooled'][m] for r in rows])
                           for m in r2.METHODS},
            }
        protocol_effects[protocol] = {}
        for m in METRICS:
            a = protocol_across[protocol][
                'snr_correct_pit_correct']['wavg'][m]['mean']
            b = protocol_across[protocol][
                'snr_correct_pit_incorrect']['wavg'][m]['mean']
            c = protocol_across[protocol][
                'snr_incorrect_pit_correct']['wavg'][m]['mean']
            d = protocol_across[protocol][
                'snr_incorrect_pit_incorrect']['wavg'][m]['mean']
            protocol_effects[protocol][m] = {
                'snr_mismatch_main_effect': float((c + d) / 2 - (a + b) / 2),
                'pit_misanchor_main_effect': float((b + d) / 2 - (a + c) / 2),
                'interaction': float(d - c - b + a),
            }

    out = {
        'experiment': 'controlled 2x2 SNR-label by PIT-anchor alignment ablation',
        'config': {
            'seeds': r2.SEEDS, 'test_seed': 99999,
            'pools_per_seed': 2688, 'bins': r2.BINS,
            'reference_fit': 'TA refpool seed 88888, fixed in all four cells',
            'snr_incorrect': 'known_snr=np.repeat(snr_kk,2); unknown_snr unchanged',
            'pit_incorrect': 'original slot-anchored pool membership; content unchanged',
            'note': 'the archived original pipeline also changed scorer fitting; '
                    'it is not a cell in this controlled factorial',
        },
        'cells': list(CELLS),
        'per_seed': per_cell,
        'across_seeds': across,
        'factorial_effects_wavg': effects,
        'protocol_contrasts': {
            'description': 'ku_only uses only U(ku); uu_only uses only U(uu); '
                           'both use the same K(kk) pool',
            'per_seed': per_protocol,
            'across_seeds': protocol_across,
            'factorial_effects_wavg': protocol_effects,
        },
        'sanity': sanity,
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print('\nFive-seed weighted-average per-SNR AUROC:')
    for name in CELLS:
        print(name)
        print('  ' + '  '.join(
            f"{m}={across[name]['wavg'][m]['mean']:.4f}"
            for m in ('energy', 'mahalanobis', 'prototype', 'routed')))
    print('\nRouted factorial effects:', effects['routed'])
    print('ku-only routed factorial effects:', protocol_effects['ku_only']['routed'])
    print('uu-only routed factorial effects:', protocol_effects['uu_only']['routed'])
    print(f'Saved {OUT}')


if __name__ == '__main__':
    main()
