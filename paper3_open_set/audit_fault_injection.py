"""
Paper 3 — Controlled fault injection for the label-audit detection boundary.

The eight checks in audit_labels.py validate label arrays against regenerated
truth. They are not a proof that score/content rows are paired to those labels.
This script injects controlled faults into the seed-42 TA dump and records
which checks fail, together with routed AUROC and closed-set accuracy effects.

Faults:
  * repeat_snr_labels: the original repeat-vs-tile SNR mismatch;
  * slot_anchored_pit_labels: the original PIT label/membership misalignment;
  * global_score_permutation: globally permute score/content rows while leaving
    every label array valid;
  * within_bin_score_permutation: permute score/content rows within each SNR
    bin, preserving every per-bin score distribution;
  * pit_content_swap_with_valid_labels: use the slot-anchored content pools but
    keep the fully valid TA labels.

The last three are counterexamples to interpreting count/multiset/sequence
checks as a general pairing certificate. Detecting them requires stable sample
IDs (or waveform/content hashes) carried through PIT and every dump stage.

Usage:
  ../.venv_verify/bin/python audit_fault_injection.py
Output:
  results/audit_fault_injection.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

from audit_labels import DEFAULT_DUMP, BINS, regenerate_expected, run_checks
from revision2_tables import BASE, RESULTS, auroc_rank

OUT = os.path.join(RESULTS, 'audit_fault_injection.json')


def load_dict(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def routed_wavg(d):
    per_bin = []
    for snr in BINS:
        mk = d['known_snr'] == snr
        mu = d['unknown_snr'] == snr
        method = 'energy' if snr <= 0 else 'prototype'
        auc = auroc_rank(d[f'{method}_score_known'][mk],
                         d[f'{method}_score_unknown'][mu])
        per_bin.append((auc, int(mk.sum()) * int(mu.sum())))
    return float(sum(a * w for a, w in per_bin) / sum(w for _, w in per_bin))


def diagnostics(d):
    pred = d['known_logits'].argmax(axis=1)
    return {
        'routed_wavg_auroc': routed_wavg(d),
        'known_closed_set_accuracy': float(np.mean(pred == d['known_mods'])),
    }


def permute_content(d, rng, within_bin=False):
    out = dict(d)
    for side in ('known', 'unknown'):
        content_keys = [f'{side}_emb', f'{side}_logits']
        content_keys += [k for k in d if k.endswith(f'_score_{side}')]
        permutation = np.arange(len(d[f'{side}_snr']))
        if within_bin:
            for snr in BINS:
                idx = np.flatnonzero(d[f'{side}_snr'] == snr)
                permutation[idx] = rng.permutation(idx)
        else:
            permutation = rng.permutation(permutation)
        for key in content_keys:
            if key in d:
                out[key] = d[key][permutation]
    return out


def main():
    exp = regenerate_expected()
    valid = load_dict(DEFAULT_DUMP)
    non_ta_path = os.path.join(RESULTS, BASE.format(42) + '_ood_scores.npz')
    non_ta = load_dict(non_ta_path)
    rng = np.random.default_rng(20261213)
    faults = {'none': valid}

    repeat = dict(valid)
    repeat['known_snr'] = np.repeat(valid['snr_kk'], 2)
    faults['repeat_snr_labels'] = repeat

    pit_labels = dict(valid)
    for key in ('unknown_mods', 'unknown_snr'):
        pit_labels[key] = non_ta[key]
    faults['slot_anchored_pit_labels'] = pit_labels

    faults['global_score_permutation'] = permute_content(valid, rng)
    faults['within_bin_score_permutation'] = permute_content(
        valid, rng, within_bin=True)

    pit_content = dict(valid)
    for key in non_ta:
        if (key.endswith('_score_known') or key.endswith('_score_unknown')
                or key in ('known_emb', 'unknown_emb',
                           'known_logits', 'unknown_logits')):
            pit_content[key] = non_ta[key]
    faults['pit_content_swap_with_valid_labels'] = pit_content

    baseline_diag = diagnostics(valid)
    out = {
        'experiment': 'controlled audit fault injection',
        'seed': 42,
        'baseline': baseline_diag,
        'detection_boundary': 'label-array checks do not certify score/content '
                              'row identity; stable sample IDs or content hashes '
                              'are required for that stronger guarantee',
        'faults': {},
    }
    for name, d in faults.items():
        checks = run_checks(d, exp, verbose=False)
        diag = diagnostics(d)
        out['faults'][name] = {
            'n_passed': sum(c['passed'] for c in checks),
            'n_checks': len(checks),
            'all_checks_passed': all(c['passed'] for c in checks),
            'failed_checks': [c['name'] for c in checks if not c['passed']],
            **diag,
            'delta_routed_wavg_from_baseline':
                diag['routed_wavg_auroc'] - baseline_diag['routed_wavg_auroc'],
            'delta_closed_set_accuracy_from_baseline':
                diag['known_closed_set_accuracy']
                - baseline_diag['known_closed_set_accuracy'],
        }
        print(f"{name}: {out['faults'][name]['n_passed']}/"
              f"{out['faults'][name]['n_checks']} pass; "
              f"routed={diag['routed_wavg_auroc']:.4f}; "
              f"cls={diag['known_closed_set_accuracy']:.4f}; "
              f"failed={out['faults'][name]['failed_checks']}")

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'Saved {OUT}')


if __name__ == '__main__':
    main()
