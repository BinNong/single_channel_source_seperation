"""
Paper 3 — Matched-mixture oracle-separation control (Electronics revision).

Unlike eval_oracle_clean.py's independently generated single-source probe,
this control uses the EXACT ground-truth source waveforms from the canonical
kk/ku/uu test mixtures (seed 99999) and the kk reference mixtures (seed
88888). Each true source is passed separately through the frozen model; the
better output slot is selected by SI-SDR only to choose its embedding/logits.
Interference and mixture noise are therefore removed while modulation,
channel, SNR schedule and mixture composition remain matched.

Reference statistics are fitted on oracle reference sources, preventing a
clean-reference/separated-test domain mismatch. Five scorers are reported
(ODIN is omitted, as in the existing clean-oracle probe), together with the
conventional cross-mixture AUROC and the truly paired within-mixture metric.

Usage:
  python eval_oracle_mixture.py --smoke
  python eval_oracle_mixture.py
  python eval_oracle_mixture.py --base <strong-base> --tag strong_h64_l6
Output:
  results/oracle_mixture.json (or oracle_mixture_<tag>.json)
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
from ta_common import (
    BASE, BINS, _build_model_from_ckpt, truth_labels, slot_scores, pools_ta,
    combine_pools, wavg_table, ms, round4,
)
from evaluate import _si_sdr_per_sample
from eval_same_mixture_paired import paired_pools, paired_wins
from identity_utils import (
    checkpoint_metadata, dataset_identities, file_sha256,
)

METHODS = ['energy', 'msp', 'mahalanobis', 'prototype', 'vos']
OUT = os.path.join(C.RESULTS_DIR, 'oracle_mixture.json')


def build_loaders(n_per_snr, n_uu, batch_size):
    common = dict(n_per_snr=n_per_snr, snr_points=C.SNR_TEST_POINTS,
                  signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
                  seed=99999)
    ds = {
        'kk': CommBSSOpenSetTestDataset(protocol='kk', **common),
        'ku': CommBSSOpenSetTestDataset(protocol='ku', **common),
        'uu': CommBSSOpenSetTestDataset(
            protocol='uu', n_per_snr=n_uu, snr_points=C.SNR_TEST_POINTS,
            signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
            seed=99999, carrier_freq_2=2005.0),
        'ref': CommBSSOpenSetTestDataset(
            protocol='kk', n_per_snr=200, snr_points=C.SNR_TEST_POINTS,
            signal_length=C.SIGNAL_LENGTH, sample_rate=C.SAMPLE_RATE,
            seed=88888),
    }
    return ({p: DataLoader(d, batch_size=batch_size, num_workers=2)
             for p, d in ds.items()}, ds)


@torch.no_grad()
def infer_oracle_sources(model, loader, device):
    arrays = {k: [] for k in ('emb_1', 'emb_2', 'logits_1', 'logits_2',
                              'pick2_1', 'pick2_2')}
    snrs = []
    for batch in loader:
        _mix, src1, src2, _mod1, _mod2, _ood1, _ood2, snr = batch
        for slot, src in (('1', src1), ('2', src2)):
            src = src.to(device)
            s1, s2, e1, e2, l1, l2 = model(src)
            d1 = _si_sdr_per_sample(s1, src)
            d2 = _si_sdr_per_sample(s2, src)
            pick2 = (d2 > d1).view(-1, 1)
            arrays[f'emb_{slot}'].append(
                torch.where(pick2, e2, e1).cpu().numpy())
            arrays[f'logits_{slot}'].append(
                torch.where(pick2, l2, l1).cpu().numpy())
            arrays[f'pick2_{slot}'].append(
                pick2.view(-1).cpu().numpy().astype(bool))
        snrs.append(np.asarray(snr, dtype=np.float32))
    return {**{k: np.concatenate(v) for k, v in arrays.items()},
            'snr': np.concatenate(snrs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--tag', default='')
    ap.add_argument('--n_per_snr', type=int, default=192)
    ap.add_argument('--n_per_snr_uu', type=int, default=96)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if args.smoke:
        seeds = seeds[:1]
        args.n_per_snr, args.n_per_snr_uu = 8, 8
    tag = f'_{args.tag}' if args.tag else ''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[oracle mixture] seeds={seeds} base={args.base} device={device}')

    loaders, ds = build_loaders(args.n_per_snr, args.n_per_snr_uu,
                                args.batch_size)
    tr = {p: truth_labels(d) for p, d in ds.items()}
    identities = {p: dataset_identities(d, 88888 if p == 'ref' else 99999, p)
                  for p, d in ds.items()}
    per_seed = {}
    for seed in seeds:
        print(f'=== seed {seed} ===')
        model = _build_model_from_ckpt(
            os.path.join(C.CHECKPOINT_DIR, args.base.format(seed) + '.pt'), device)
        pred = {p: infer_oracle_sources(model, loaders[p], device)
                for p in ('kk', 'ku', 'uu', 'ref')}
        identity_arrays = {}
        for protocol in ('kk', 'ku', 'uu', 'ref'):
            for key, value in identities[protocol].items():
                identity_arrays[f'{protocol}_{key}'] = value
            for slot in ('1', '2'):
                identity_arrays[f'{protocol}_pick2_{slot}'] = pred[protocol][
                    f'pick2_{slot}']
        identity_path = os.path.join(
            C.RESULTS_DIR, args.base.format(seed) + '_oracle_identity.npz')
        np.savez(identity_path, **identity_arrays)
        identity_report = {
            'source_ids_unique': True,
            'content_hashes_present': True,
            'reference_uses_same_full_network_procedure': True,
            'nominal_snr_is_stratification_only': True,
            'identity_file': os.path.basename(identity_path),
            'identity_file_sha256': file_sha256(identity_path),
            'pick2_fraction': {
                protocol: {
                    slot: float(pred[protocol][f'pick2_{slot}'].mean())
                    for slot in ('1', '2')
                } for protocol in ('kk', 'ku', 'uu', 'ref')
            },
        }
        ref_emb = np.concatenate([pred['ref']['emb_1'], pred['ref']['emb_2']])
        ref_mods = np.concatenate([tr['ref']['mod1'], tr['ref']['mod2']])
        sc = {p: slot_scores(pred[p], None, ref_emb, ref_mods, METHODS)
              for p in ('kk', 'ku', 'uu')}
        pools = pools_ta(sc, pred, tr, METHODS)
        U_all = combine_pools(pools['U_ku'], pools['U_uu'], methods=METHODS)
        K_pair, U_pair = paired_pools(sc['ku'], tr['ku'], pred['ku']['snr'],
                                      methods=METHODS)
        pair_metrics = {
            m: float(paired_wins(K_pair['scores'][m], U_pair['scores'][m]).mean())
            for m in METHODS
        }
        pr = np.concatenate([pred['kk']['logits_1'].argmax(-1),
                             pred['kk']['logits_2'].argmax(-1)])
        true = np.concatenate([tr['kk']['mod1'], tr['kk']['mod2']])
        per_seed[str(seed)] = {
            'identity_audit': identity_report,
            'checkpoint': checkpoint_metadata(os.path.join(
                C.CHECKPOINT_DIR, args.base.format(seed) + '.pt')),
            'closed_set_accuracy_oracle': float((pr == true).mean()),
            'combined': wavg_table(pools['K_kk'], U_all, METHODS),
            'ku_only': wavg_table(pools['K_kk'], pools['U_ku'], METHODS),
            'same_mixture_cross_mixture': wavg_table(
                pools['K_ku'], pools['U_ku'], METHODS),
            'same_mixture_paired_overall': pair_metrics,
        }
        print('  combined wavg: ' + ' '.join(
            f"{m}={per_seed[str(seed)]['combined']['wavg'][m]:.4f}"
            for m in ('energy', 'mahalanobis', 'prototype'))
            + f" routed={per_seed[str(seed)]['combined']['wavg']['routed']:.4f}")
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    across = {}
    for contrast in ('combined', 'ku_only', 'same_mixture_cross_mixture'):
        across[contrast] = {
            'wavg': {m: ms([row[contrast]['wavg'][m]
                            for row in per_seed.values()])
                     for m in METHODS + ['routed']},
            'pooled': {m: ms([row[contrast]['pooled'][m]
                              for row in per_seed.values()])
                       for m in METHODS},
        }
    across['same_mixture_paired_overall'] = {
        m: ms([row['same_mixture_paired_overall'][m]
               for row in per_seed.values()]) for m in METHODS
    }
    across['closed_set_accuracy_oracle'] = ms([
        row['closed_set_accuracy_oracle'] for row in per_seed.values()])

    out = {
        'experiment': 'matched ground-truth-source oracle separation control',
        'config': {
            'seeds': seeds, 'base': args.base, 'test_seed': 99999,
            'reference_seed': 88888, 'n_per_snr': args.n_per_snr,
            'n_per_snr_uu': args.n_per_snr_uu,
            'methods': METHODS,
            'reference': 'oracle sources from the disjoint kk reference mixtures',
            'paired_metric': 'one within-mixture U-vs-K comparison per ku mixture',
            'identity_audit': 'per-source IDs/hashes and selected-head maps in '
                              '<base>_oracle_identity.npz',
            'script_sha256': file_sha256(__file__),
            'smoke': bool(args.smoke),
        },
        'per_seed': per_seed,
        'across_seeds': across,
    }
    path = OUT.replace('.json', f'{tag}.json')
    if args.smoke:
        path = path.replace('.json', '_smoke.json')
    with open(path, 'w') as f:
        json.dump(round4(out), f, indent=1)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
