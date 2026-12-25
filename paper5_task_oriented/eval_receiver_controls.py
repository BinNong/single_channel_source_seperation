"""Paper 5 — genie timing/phase controls for the diagnostic receiver.

The trained separator, oracle-K slot selection, and Hungarian pairing are
held fixed.  Only the compensated receiver changes:
    fixed         : published zero-delay grid + one burst phase coefficient
    timing        : genie sampling-offset search by waveform correlation
    phase         : fixed grid + 33-symbol genie phase tracking
    timing_phase  : both controls
Oracle-K is used deliberately to isolate receiver artifacts from counting.
The default path remains bit-compatible with ser_comp.py.

Usage:
    python eval_receiver_controls.py --configs mse --seeds 42 \
        --n_per_cell 2 --snr_points 0 20 --out_dir results/receiver_controls_smoke
    python eval_receiver_controls.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

import config as C
from data_generator_vark import CommBSSVarKTestDataset, IDX_TO_MOD, MOD_TYPES
from evaluate import _si_sdr_np, build_model_from_ckpt
from ser_comp import compute_ser_ber_compensated

MODES = {
    'fixed': (False, False),
    'timing': (True, False),
    'phase': (False, True),
    'timing_phase': (True, True),
}
CONFIGS = {
    'sisdr': 'slot_h64_l4_k13_bs16_lr0.001_sisdr_s{}_best.pt',
    'mse': 'slot_h64_l4_k13_bs16_lr0.001_mse_s{}_best.pt',
    'ser': 'slot_h64_l4_k13_bs16_lr0.001_ser_s{}_best.pt',
    'ser_mse': 'slot_h64_l4_k13_bs16_lr0.001_ser_mse_s{}_best.pt',
}


def _aggregate(records: list[dict]) -> dict:
    out = {
        'n_pairs': len(records),
        'ser': float(np.mean([r['ser'] for r in records])),
        'ber': float(np.mean([r['ber'] for r in records])),
    }
    for key in ('k', 'snr', 'mod'):
        values = sorted({r[key] for r in records})
        out[f'per_{key}'] = {}
        for value in values:
            subset = [r for r in records if r[key] == value]
            out[f'per_{key}'][str(value)] = {
                'n_pairs': len(subset),
                'ser': float(np.mean([r['ser'] for r in subset])),
                'ber': float(np.mean([r['ber'] for r in subset])),
            }
    return out


@torch.no_grad()
def evaluate_run(args, config_name: str, seed: int, loader) -> dict:
    name = CONFIGS[config_name].format(seed)
    ckpt = os.path.join(args.ckpt_dir, name)
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f'Missing checkpoint: {ckpt}')
    model, arch, _ = build_model_from_ckpt(ckpt, C.DEVICE)
    if arch != 'slot':
        raise ValueError(f'Receiver-control experiment expects slot, got {arch}')
    records = {mode: [] for mode in MODES}
    for mix, sources, _occ, k, snr, mods, carriers in loader:
        carriers_np = carriers.numpy()
        src_np = sources.numpy()
        mods_np = mods.numpy()
        k_np = k.numpy()
        snr_np = np.asarray(snr)
        mix = mix.to(C.DEVICE)
        out = model(mix)
        slots, occ_logits = out[0], out[1]
        slots_np = slots.cpu().numpy()
        occ_np = torch.sigmoid(occ_logits).cpu().numpy()
        mix_np = mix.cpu().numpy()
        for b in range(mix.shape[0]):
            kt = int(k_np[b])
            order = np.argsort(-occ_np[b])[:kt]
            estimates = [slots_np[b, j] for j in order]
            srcs = [src_np[b, j, 0] for j in range(kt)]
            cost = np.asarray([[-_si_sdr_np(est, src) for est in estimates]
                               for src in srcs])
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                mod_id = int(mods_np[b, i])
                mod_name = IDX_TO_MOD[mod_id]
                for mode, (timing, phase) in MODES.items():
                    ser, ber = compute_ser_ber_compensated(
                        torch.from_numpy(estimates[j]), torch.from_numpy(srcs[i]),
                        mod_type=mod_name,
                        sample_rate=C.SignalConfig.sample_rate,
                        n_symbols=C.SignalConfig.n_symbols,
                        roll_off=C.SignalConfig.roll_off,
                        num_taps=C.SignalConfig.num_taps,
                        carrier_freq=float(carriers_np[b, i]),
                        timing_search=timing, phase_tracking=phase)
                    records[mode].append({
                        'k': kt,
                        'snr': float(snr_np[b]),
                        'mod': mod_name,
                        'ser': ser,
                        'ber': ber,
                    })
    return {
        'config': config_name,
        'seed': seed,
        'checkpoint': name,
        'slot_selection': 'oracle-K top occupancy',
        'matching': 'Hungarian on SI-SDR, fixed across receiver modes',
        'modes': {mode: _aggregate(run_records)
                  for mode, run_records in records.items()},
    }


def _mean_std(values: list[float]) -> list[float]:
    return [float(np.mean(values)), float(np.std(values))]


def summarize(runs: list[dict]) -> dict:
    summary = {}
    for config_name in sorted({r['config'] for r in runs}):
        selected = [r for r in runs if r['config'] == config_name]
        modes = {}
        for mode in MODES:
            modes[mode] = {
                'n_seeds': len(selected),
                'ser_mean_std': _mean_std(
                    [r['modes'][mode]['ser'] for r in selected]),
                'ber_mean_std': _mean_std(
                    [r['modes'][mode]['ber'] for r in selected]),
            }
        modes['timing_minus_fixed'] = {
            'ser_mean_std': _mean_std([
                r['modes']['timing']['ser'] - r['modes']['fixed']['ser']
                for r in selected]),
            'ber_mean_std': _mean_std([
                r['modes']['timing']['ber'] - r['modes']['fixed']['ber']
                for r in selected]),
        }
        modes['phase_minus_fixed'] = {
            'ser_mean_std': _mean_std([
                r['modes']['phase']['ser'] - r['modes']['fixed']['ser']
                for r in selected]),
            'ber_mean_std': _mean_std([
                r['modes']['phase']['ber'] - r['modes']['fixed']['ber']
                for r in selected]),
        }
        modes['timing_phase_minus_fixed'] = {
            'ser_mean_std': _mean_std([
                r['modes']['timing_phase']['ser'] - r['modes']['fixed']['ser']
                for r in selected]),
            'ber_mean_std': _mean_std([
                r['modes']['timing_phase']['ber'] - r['modes']['fixed']['ber']
                for r in selected]),
        }
        summary[config_name] = {'modes': modes}
    return summary


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_per_cell', type=int, default=C.DataConfig.test_n_per_cell)
    p.add_argument('--snr_points', type=float, nargs='+',
                   default=C.SignalConfig.snr_test_points)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--configs', nargs='+', choices=list(CONFIGS),
                   default=list(CONFIGS))
    p.add_argument('--ckpt_dir', default=C.CHECKPOINT_DIR)
    p.add_argument('--out_dir', default=os.path.join(
        C.RESULTS_DIR, 'receiver_controls'))
    return p.parse_args()


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ds = CommBSSVarKTestDataset(
        n_per_cell=args.n_per_cell, snr_points=args.snr_points,
        mod_types=MOD_TYPES, k_lo=1, k_hi=3, k_extrap=4, k_slots=4,
        signal_length=C.SignalConfig.signal_length,
        sample_rate=C.SignalConfig.sample_rate,
        carrier_base=C.SignalConfig.carrier_base,
        freq_gap_range=C.SignalConfig.freq_gap_range,
        seed=C.DataConfig.test_seed, return_carriers=True)
    ds.samples = [s for s in ds.samples if s['k'] <= 3]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    print(f'Receiver controls: {len(ds)} mixtures; oracle-K pairing; '
          f'configs={args.configs}; seeds={args.seeds}', flush=True)
    runs = []
    for config_name in args.configs:
        for seed in args.seeds:
            result = evaluate_run(args, config_name, seed, loader)
            runs.append(result)
            path = os.path.join(args.out_dir, f'{config_name}_s{seed}.json')
            with open(path, 'w') as f:
                json.dump(result, f, indent=2)
            fixed = result['modes']['fixed']
            both = result['modes']['timing_phase']
            print(f'{config_name} s{seed}: fixed {fixed["ser"]:.4f}/'
                  f'{fixed["ber"]:.4f}; timing+phase {both["ser"]:.4f}/'
                  f'{both["ber"]:.4f}; saved {path}', flush=True)
    summary = {
        'design': {
            'test_seed': C.DataConfig.test_seed,
            'n_per_cell': args.n_per_cell,
            'snr_points': args.snr_points,
            'slot_selection': 'oracle-K top occupancy',
            'modes': MODES,
        },
        'summary': summarize(runs),
    }
    summary_path = os.path.join(args.out_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'saved {summary_path}', flush=True)


if __name__ == '__main__':
    main()
