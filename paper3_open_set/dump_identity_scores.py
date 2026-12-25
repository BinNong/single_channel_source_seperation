"""Identity-certified six-scorer dumps for the canonical Paper 3 evaluation.

Each raw network head is linked to a stable true-source ID through the recorded
PIT permutation. Source/mixture IDs and SHA-256 waveform hashes are stored next
to embeddings, logits and all six scores. Existing TA and paired dumps are
recomputed and compared, so the audit certifies the reported results rather
than merely recommending IDs for future work.

Usage:
  python dump_identity_scores.py --seeds 42,43,44,45,46
  python dump_identity_scores.py --seeds 42,43,44 \
    --base openset_cse_h64_l6_bs8_lr0.001_alpha1.0_seed{}_strong_best \
    --tag strong_h64_l6
Output:
  results/<base>_identity_scores.npz
  results/identity_audit[_tag].json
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
from eval_same_mixture_paired import paired_pools
from identity_utils import (
    checkpoint_metadata, dataset_identities, file_sha256,
    ids_from_source_indices, max_abs_diff, raw_head_source_indices,
)
from ta_common import (
    BASE, METHODS6, ODIN_EPS, ODIN_T, _build_model_from_ckpt,
    _collect_predictions, collect_odin, slot_scores, truth_labels,
)

TOLERANCE = 1e-4


def build_datasets(n_per_snr, n_per_snr_uu):
    common = dict(
        n_per_snr=n_per_snr, snr_points=C.SNR_TEST_POINTS,
        signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE, seed=99999,
    )
    return {
        'kk': CommBSSOpenSetTestDataset(protocol='kk', **common),
        'ku': CommBSSOpenSetTestDataset(protocol='ku', **common),
        'uu': CommBSSOpenSetTestDataset(
            protocol='uu', n_per_snr=n_per_snr_uu,
            snr_points=C.SNR_TEST_POINTS, signal_length=C.SIGNAL_LENGTH,
            sample_rate=C.SAMPLE_RATE, seed=99999, carrier_freq_2=2005.0,
        ),
        'ref': CommBSSOpenSetTestDataset(
            protocol='kk', n_per_snr=200, snr_points=C.SNR_TEST_POINTS,
            signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
            seed=88888,
        ),
    }


def compare_stored(seed, base, tag, pred, odin, sc, identities, ref_emb):
    dump = np.load(os.path.join(C.RESULTS_DIR, base + '_ood_scores_ta.npz'))
    ku = identities['ku']
    to1, to2 = ku['ood1'], ku['ood2']
    expected = {
        'known_emb': np.concatenate([pred['kk']['emb_1'], pred['kk']['emb_2']]),
        'unknown_emb': np.concatenate([
            pred['ku']['emb_1'][to1], pred['ku']['emb_2'][to2],
            pred['uu']['emb_1'], pred['uu']['emb_2'],
        ]),
        'known_logits': np.concatenate([
            pred['kk']['logits_1'], pred['kk']['logits_2']]),
        'unknown_logits': np.concatenate([
            pred['ku']['logits_1'][to1], pred['ku']['logits_2'][to2],
            pred['uu']['logits_1'], pred['uu']['logits_2'],
        ]),
    }
    checks = {f'{key}_max_abs_diff': max_abs_diff(dump[key], value)
              for key, value in expected.items()}
    expected_arrays = {
        'known_mods': np.concatenate([
            identities['kk']['mod1'], identities['kk']['mod2']]),
        'unknown_mods': np.concatenate([
            ku['mod1'][to1], ku['mod2'][to2],
            identities['uu']['mod1'], identities['uu']['mod2'],
        ]),
        'known_snr': np.tile(pred['kk']['snr'], 2),
        'unknown_snr': np.concatenate([
            pred['ku']['snr'][to1], pred['ku']['snr'][to2],
            pred['uu']['snr'], pred['uu']['snr'],
        ]),
    }
    for key, value in expected_arrays.items():
        checks[key + '_exact'] = bool(np.array_equal(dump[key], value))

    ref = np.load(os.path.join(C.RESULTS_DIR, base + '_refpool_ta.npz'))
    checks['reference_emb_max_abs_diff'] = max_abs_diff(ref['ref_emb'], ref_emb)
    checks['reference_mods_exact'] = bool(np.array_equal(
        ref['ref_mods'], np.concatenate([
            identities['ref']['mod1'], identities['ref']['mod2']])))

    od = np.load(os.path.join(
        C.RESULTS_DIR, base + '_odin_eps0.005_T1000_ta.npz'))
    expected_odin = {
        'odin_score_known': np.concatenate([
            odin['kk']['odin_1'], odin['kk']['odin_2']]),
        'odin_score_unknown': np.concatenate([
            odin['ku']['odin_1'][to1], odin['ku']['odin_2'][to2],
            odin['uu']['odin_1'], odin['uu']['odin_2'],
        ]),
    }
    for key, value in expected_odin.items():
        checks[key + '_max_abs_diff'] = max_abs_diff(od[key], value)

    paired_path = os.path.join(
        C.RESULTS_DIR,
        f'paired_same_mixture{tag}_seed{seed}.npz',
    )
    if os.path.exists(paired_path):
        stored = np.load(paired_path)
        known, unknown = paired_pools(
            sc['ku'], truth_from_identities(ku), pred['ku']['snr'], METHODS6)
        for method in METHODS6:
            checks[f'paired_{method}_known_max_abs_diff'] = max_abs_diff(
                stored[f'known_{method}'], known['scores'][method])
            checks[f'paired_{method}_unknown_max_abs_diff'] = max_abs_diff(
                stored[f'unknown_{method}'], unknown['scores'][method])
    checks['all_passed'] = all(
        value <= TOLERANCE if key.endswith('max_abs_diff') else bool(value)
        for key, value in checks.items() if key != 'all_passed'
    )
    return checks


def truth_from_identities(identity):
    return {key: identity[key] for key in ('mod1', 'mod2', 'ood1', 'ood2')}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--tag', default='')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--n_per_snr', type=int, default=192)
    ap.add_argument('--n_per_snr_uu', type=int, default=96)
    args = ap.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    tag = f'_{args.tag}' if args.tag else ''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets = build_datasets(args.n_per_snr, args.n_per_snr_uu)
    loaders = {p: DataLoader(ds, batch_size=args.batch_size, num_workers=2)
               for p, ds in datasets.items()}
    identities = {
        p: dataset_identities(ds, 88888 if p == 'ref' else 99999, p)
        for p, ds in datasets.items()
    }
    truths = {p: truth_labels(ds) for p, ds in datasets.items()}
    out = {
        'experiment': 'score-sample identity certification for canonical results',
        'config': {
            'seeds': seeds, 'base': args.base, 'test_seed': 99999,
            'reference_seed': 88888, 'tolerance': TOLERANCE,
            'identity': 'ts<seed>:<protocol>:m<index>:s<1|2>',
            'hash': 'SHA-256 of dtype, shape and contiguous waveform bytes',
            'script_sha256': file_sha256(__file__),
        },
        'per_seed': {},
    }
    for seed in seeds:
        base = args.base.format(seed)
        checkpoint = os.path.join(C.CHECKPOINT_DIR, base + '.pt')
        print(f'=== identity audit seed {seed}: {base} ===', flush=True)
        model = _build_model_from_ckpt(checkpoint, device)
        pred, odin, sc = {}, {}, {}
        for protocol in ('kk', 'ku', 'uu'):
            pred[protocol] = _collect_predictions(
                model, loaders[protocol], device)
            odin[protocol] = collect_odin(
                model, loaders[protocol], device, ODIN_T, ODIN_EPS)
            if not np.array_equal(pred[protocol]['pit_swap'],
                                  odin[protocol]['pit_swap']):
                raise AssertionError(f'PIT mismatch in ODIN: seed {seed} {protocol}')
        pred['ref'] = _collect_predictions(model, loaders['ref'], device)
        ref_emb = np.concatenate([pred['ref']['emb_1'], pred['ref']['emb_2']])
        ref_mods = np.concatenate([truths['ref']['mod1'], truths['ref']['mod2']])
        for protocol in ('kk', 'ku', 'uu'):
            sc[protocol] = slot_scores(
                pred[protocol], odin[protocol], ref_emb, ref_mods, METHODS6)

        checks = compare_stored(
            seed, base, tag, pred, odin, sc, identities, ref_emb)
        arrays = {}
        for protocol in ('kk', 'ku', 'uu', 'ref'):
            identity = identities[protocol]
            for key, value in identity.items():
                arrays[f'{protocol}_{key}'] = value
            for key in ('emb_1', 'emb_2', 'logits_1', 'logits_2',
                        'si_sdr_1', 'si_sdr_2', 'snr', 'pit_swap'):
                arrays[f'{protocol}_{key}'] = pred[protocol][key]
            raw1, raw2 = raw_head_source_indices(pred[protocol]['pit_swap'])
            arrays[f'{protocol}_raw_head1_source_id'] = ids_from_source_indices(
                identity, raw1)
            arrays[f'{protocol}_raw_head2_source_id'] = ids_from_source_indices(
                identity, raw2)
            if protocol != 'ref':
                for method in METHODS6:
                    arrays[f'{protocol}_{method}_1'] = sc[protocol]['1'][method]
                    arrays[f'{protocol}_{method}_2'] = sc[protocol]['2'][method]
            expected_mod1 = np.where(pred[protocol]['pit_swap'],
                                     identity['mod2'], identity['mod1'])
            if not np.array_equal(pred[protocol]['mod1_idx'], expected_mod1):
                raise AssertionError('PIT label-permutation reproduction failed')
        dump_path = os.path.join(
            C.RESULTS_DIR, base + '_identity_scores.npz')
        np.savez(dump_path, **arrays)
        out['per_seed'][str(seed)] = {
            'checkpoint': checkpoint_metadata(checkpoint),
            'identity_dump': os.path.basename(dump_path),
            'identity_dump_sha256': file_sha256(dump_path),
            'pit_swap_fraction': {
                p: float(pred[p]['pit_swap'].mean()) for p in ('kk', 'ku', 'uu', 'ref')},
            'checks': checks,
        }
        print(f"  swap ku={out['per_seed'][str(seed)]['pit_swap_fraction']['ku']:.4f}; "
              f"all checks={checks['all_passed']}; saved {dump_path}", flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    out['all_passed'] = all(row['checks']['all_passed']
                            for row in out['per_seed'].values())
    path = os.path.join(C.RESULTS_DIR, f'identity_audit{tag}.json')
    with open(path, 'w') as handle:
        json.dump(out, handle, indent=1)
    print(f'Saved {path}; all_passed={out["all_passed"]}', flush=True)
    if not out['all_passed']:
        raise RuntimeError('identity audit failed; inspect JSON')


if __name__ == '__main__':
    main()
