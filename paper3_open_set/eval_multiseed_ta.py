"""
Paper 3 — Review-2 experiment C, truth-anchored variant.

Test seeds 100001/100002/100003 plus the canonical 99999 realization;
five frozen model seeds; six scorers + routed. Pool membership and the
seed-88888 reference fit are both truth-anchored. Stable source IDs, waveform
hashes and raw PIT head mappings are checked and saved for every realization.

Validation: on test seed 99999 the fully TA combined wavg must match
protocol_split_ta.json (routed 0.5077, mahalanobis 0.5291,
prototype 0.5178, vos 0.5175, energy 0.4314, msp 0.3936, odin 0.4354)
within +-0.002 before the new test seeds are run.

Output: results/multiseed_test_ta.json (smoke: multiseed_test_ta_smoke.json).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != _HERE:
    sys.path.insert(0, _HERE)

import config as C
from data_generator_extended import CommBSSOpenSetTestDataset
from evaluate import _build_model_from_ckpt, _collect_predictions
from odin_dump import collect_odin
from open_set_metrics import auroc
from eval_protocol_split import (
    METHODS, BINS, BASE, ODIN_EPS, ODIN_T, _ms, _round,
)
from eval_truth_anchor import truth_labels
from identity_utils import (
    dataset_identities, ids_from_source_indices, raw_head_source_indices,
)
from ta_common import slot_scores

NEW_TEST_SEEDS = [100001, 100002, 100003]
VALIDATION_TEST_SEED = 99999
TA_BASELINE_WAVG = {'energy': 0.4314, 'msp': 0.3936, 'odin': 0.4354,
                    'mahalanobis': 0.5291, 'prototype': 0.5178,
                    'vos': 0.5175, 'routed': 0.5077}
SANITY_TOL = 0.002


def build_loaders_with_datasets(test_seed, n_per_snr, n_per_snr_uu, batch_size):
    common = dict(n_per_snr=n_per_snr, snr_points=C.SNR_TEST_POINTS,
                  signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
                  seed=test_seed)
    ds = {
        'kk': CommBSSOpenSetTestDataset(protocol='kk', **common),
        'ku': CommBSSOpenSetTestDataset(protocol='ku', **common),
        'uu': CommBSSOpenSetTestDataset(
            n_per_snr=n_per_snr_uu, snr_points=C.SNR_TEST_POINTS,
            signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
            seed=test_seed, protocol='uu', carrier_freq_2=2005.0),
    }
    return ({p: DataLoader(d, batch_size=batch_size, num_workers=2)
             for p, d in ds.items()}, ds)


def eval_group_ta(model, loaders, truth, identities, ref_emb, ref_mods, device):
    """One identity-audited (model, test-seed) group with TA pool membership."""
    pred, odin, sc = {}, {}, {}
    manifest, identity_report = {}, {}
    for p in ('kk', 'ku', 'uu'):
        pred[p] = _collect_predictions(model, loaders[p], device)
        odin[p] = collect_odin(model, loaders[p], device, ODIN_T, ODIN_EPS)
        if not np.array_equal(pred[p]['pit_swap'], odin[p]['pit_swap']):
            raise AssertionError(f'ordinary/ODIN PIT mismatch: {p}')
        sc[p] = slot_scores(pred[p], odin[p], ref_emb, ref_mods, METHODS)
        assert len(truth[p]['mod1']) == len(pred[p]['snr'])
        for key, value in identities[p].items():
            manifest[f'{p}_{key}'] = value
        raw1, raw2 = raw_head_source_indices(pred[p]['pit_swap'])
        manifest[f'{p}_raw_head1_source_id'] = ids_from_source_indices(
            identities[p], raw1)
        manifest[f'{p}_raw_head2_source_id'] = ids_from_source_indices(
            identities[p], raw2)
        manifest[f'{p}_pit_swap'] = pred[p]['pit_swap']
        identity_report[p] = {
            'ordinary_odin_swap_exact': True,
            'source_ids_unique': True,
            'content_hashes_present': True,
            'pit_swap_fraction': float(pred[p]['pit_swap'].mean()),
        }

    to1, to2 = truth['ku']['ood1'], truth['ku']['ood2']
    k_scores = {m: np.concatenate([sc['kk']['1'][m], sc['kk']['2'][m]])
                for m in METHODS}
    k_snr = np.tile(pred['kk']['snr'], 2)
    u_scores = {m: np.concatenate([sc['ku']['1'][m][to1], sc['ku']['2'][m][to2],
                                   sc['uu']['1'][m], sc['uu']['2'][m]])
                for m in METHODS}
    u_snr = np.concatenate([pred['ku']['snr'][to1], pred['ku']['snr'][to2],
                            pred['uu']['snr'], pred['uu']['snr']])

    per_bin = {}
    for s in BINS:
        mk, mu = k_snr == s, u_snr == s
        nk, nu = int(mk.sum()), int(mu.sum())
        aucs = {m: auroc(k_scores[m][mk], u_scores[m][mu]) for m in METHODS}
        per_bin[str(int(s))] = {'n_known': nk, 'n_unknown': nu, **aucs,
                                'routed': aucs['energy' if s <= 0 else 'prototype']}

    def wavg(m):
        num = sum(v[m] * v['n_known'] * v['n_unknown'] for v in per_bin.values())
        den = sum(v['n_known'] * v['n_unknown'] for v in per_bin.values())
        return num / den if den else float('nan')

    result = {'per_bin': per_bin,
              'wavg': {m: wavg(m) for m in METHODS + ['routed']},
              'pooled': {m: auroc(k_scores[m], u_scores[m]) for m in METHODS}}
    return result, manifest, identity_report


def get_args():
    p = argparse.ArgumentParser(description='Multi-test-seed, truth-anchored')
    p.add_argument('--seeds', type=str, default='42,43,44,45,46')
    p.add_argument('--test_seeds', type=str,
                   default=','.join(str(s) for s in NEW_TEST_SEEDS))
    p.add_argument('--n_per_snr', type=int, default=192)
    p.add_argument('--n_per_snr_uu', type=int, default=96)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--smoke', action='store_true',
                   help='1 model seed, 99999 + first new seed, n=8')
    p.add_argument('--out_dir', type=str, default=C.RESULTS_DIR)
    return p.parse_args()


def main():
    args = get_args()
    model_seeds = [int(s) for s in args.seeds.split(',')]
    test_seeds = [int(s) for s in args.test_seeds.split(',')]
    n_per_snr, n_uu = args.n_per_snr, args.n_per_snr_uu
    if args.smoke:
        model_seeds = model_seeds[:1]
        test_seeds = test_seeds[:1]
        n_per_snr, n_uu = 8, 8
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[eval_multiseed_ta] model_seeds={model_seeds} test_seeds={test_seeds} '
          f'n={n_per_snr}/{n_uu} device={device}')

    refpools = {sd: np.load(os.path.join(C.RESULTS_DIR,
                                         BASE.format(sd) + '_refpool_ta.npz'))
                for sd in model_seeds}
    models = {sd: _build_model_from_ckpt(
        os.path.join(C.CHECKPOINT_DIR, BASE.format(sd) + '.pt'), device)
        for sd in model_seeds}

    per_group = {}
    sanity = {'checked': False}

    def run_test_seed(ts):
        loaders, ds = build_loaders_with_datasets(ts, n_per_snr, n_uu,
                                                  args.batch_size)
        truth = {p: truth_labels(d) for p, d in ds.items()}
        identities = {p: dataset_identities(d, ts, p) for p, d in ds.items()}
        print(f'--- test seed {ts} ---')
        manifests = {}
        for sd in model_seeds:
            r, manifest, identity_report = eval_group_ta(
                models[sd], loaders, truth, identities,
                refpools[sd]['ref_emb'], refpools[sd]['ref_mods'], device)
            per_group[f'ts{ts}_sd{sd}'] = {
                'test_seed': ts, 'model_seed': sd, **r,
                'identity_audit': identity_report,
            }
            manifests[str(sd)] = manifest
            print(f'  sd{sd}: ' + '  '.join(f'{m}={r["wavg"][m]:.4f}' for m in METHODS)
                  + f'  routed={r["wavg"]["routed"]:.4f}')
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        first = manifests[str(model_seeds[0])]
        arrays = {key: value for key, value in first.items()
                  if not key.endswith('pit_swap') and
                  not key.endswith('raw_head1_source_id') and
                  not key.endswith('raw_head2_source_id')}
        for sd, manifest in manifests.items():
            for p in ('kk', 'ku', 'uu'):
                arrays[f'sd{sd}_{p}_pit_swap'] = manifest[f'{p}_pit_swap']
                arrays[f'sd{sd}_{p}_raw_head1_source_id'] = manifest[
                    f'{p}_raw_head1_source_id']
                arrays[f'sd{sd}_{p}_raw_head2_source_id'] = manifest[
                    f'{p}_raw_head2_source_id']
        manifest_path = os.path.join(
            args.out_dir, f'multiseed_identity_ts{ts}.npz')
        np.savez(manifest_path, **arrays)
        print(f'  identity manifest saved: {manifest_path}')

    # validation on the canonical test seed first
    run_test_seed(VALIDATION_TEST_SEED)
    if not args.smoke:
        means = {m: float(np.mean([per_group[f'ts{VALIDATION_TEST_SEED}_sd{sd}']['wavg'][m]
                                   for sd in model_seeds]))
                 for m in METHODS + ['routed']}
        devs = {m: abs(means[m] - TA_BASELINE_WAVG[m]) for m in TA_BASELINE_WAVG}
        passed = all(d <= SANITY_TOL for d in devs.values())
        sanity = {'checked': True, 'tol': SANITY_TOL,
                  'baseline_truth_anchored_99999': TA_BASELINE_WAVG,
                  'validation_means': means, 'abs_deviation': devs,
                  'passed': bool(passed)}
        print('\n=== SANITY: ts99999 truth-anchored vs eval_truth_anchor ===')
        for m in TA_BASELINE_WAVG:
            print(f'  {m:>11}: {means[m]:.4f} vs {TA_BASELINE_WAVG[m]:.4f} '
                  f'(|dev|={devs[m]:.4f})')
        print(f'  PASSED: {passed}')
        if not passed:
            sys.exit('STOP: truth-anchored validation on 99999 failed.')

    for ts in test_seeds:
        run_test_seed(ts)

    keys = list(per_group.keys())
    per_ts = {}
    for ts in sorted({per_group[k]['test_seed'] for k in keys}):
        gk = [k for k in keys if per_group[k]['test_seed'] == ts]
        per_ts[str(ts)] = {m: _ms([per_group[k]['wavg'][m] for k in gk])
                           for m in METHODS + ['routed']}
    new_keys = [k for k in keys if per_group[k]['test_seed'] != VALIDATION_TEST_SEED]
    per_ms = {}
    for sd in model_seeds:
        gk = [k for k in new_keys if per_group[k]['model_seed'] == sd]
        if gk:
            per_ms[str(sd)] = {m: _ms([per_group[k]['wavg'][m] for k in gk])
                               for m in METHODS + ['routed']}
    grand = {m: _ms([per_group[k]['wavg'][m] for k in new_keys])
             for m in METHODS + ['routed']} if new_keys else {}

    out = {
        'experiment': 'multi_test_seed_robustness, TRUTH-ANCHORED labels',
        'config': {'model_seeds': model_seeds,
                   'validation_test_seed': VALIDATION_TEST_SEED,
                   'new_test_seeds': test_seeds,
                   'n_per_snr': n_per_snr, 'n_per_snr_uu': n_uu,
                   'smoke': bool(args.smoke),
                   'scorer_fit': 'TA refpool npz (kk, seed 88888); odin recomputed',
                   'labels': 'truth-anchored pool membership (dataset ood flags)',
                   'identity_audit': 'stable source IDs + waveform SHA-256 + raw PIT head map; '
                                     'multiseed_identity_ts<seed>.npz per test seed'},
        'per_group': per_group,
        'summary_per_test_seed': per_ts,
        'summary_per_model_seed_new_test_seeds': per_ms,
        'grand_summary_new_test_seeds': grand,
        'sanity': sanity,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    fname = 'multiseed_test_ta_smoke.json' if args.smoke else 'multiseed_test_ta.json'
    fpath = os.path.join(args.out_dir, fname)
    with open(fpath, 'w') as f:
        json.dump(_round(out), f, indent=1)
    print(f'\nSaved {fpath}')
    if grand:
        print('\n=== Grand summary over new-test-seed groups (TA wavg) ===')
        for m in METHODS + ['routed']:
            print(f'  {m:>11}: {grand[m]["mean"]:.4f} ± {grand[m]["std"]:.4f}')


if __name__ == '__main__':
    main()
