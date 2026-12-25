"""Receiver-side CFO, phase and timing error controls at fixed K=2.

Model outputs, oracle-K slot selection and Hungarian pairing are held fixed.
Only controlled receiver-estimation errors change, so waveform SI-SDRi and
projection output SIR are invariant by construction. These are receiver-side
mismatch probes, not a regenerated asynchronous-channel deployment test.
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
from evaluate import _si_sdr_np, _sir_np, build_model_from_ckpt
from ser_comp import compute_ser_ber_compensated

ERROR_MODES = {
    'fixed': {},
    'cfo_-5Hz': {'carrier_error_hz': -5.0},
    'cfo_-1Hz': {'carrier_error_hz': -1.0},
    'cfo_+1Hz': {'carrier_error_hz': 1.0},
    'cfo_+5Hz': {'carrier_error_hz': 5.0},
    'phase_5deg': {'phase_error_deg': 5.0},
    'phase_15deg': {'phase_error_deg': 15.0},
    'phase_30deg': {'phase_error_deg': 30.0},
    'timing_1sample': {'timing_offset_samples': 1},
    'timing_2samples': {'timing_offset_samples': 2},
    'timing_4samples': {'timing_offset_samples': 4},
    'timing_8samples': {'timing_offset_samples': 8},
}


def _aggregate(records: list[dict]) -> dict:
    return {
        'n_pairs': len(records),
        'ser': float(np.mean([r['ser'] for r in records])),
        'ber': float(np.mean([r['ber'] for r in records])),
        'si_sdri_db': float(np.mean([r['si_sdri_db'] for r in records])),
        'output_sir_db': float(np.mean([r['output_sir_db'] for r in records])),
    }


def _group(records: list[dict], key: str) -> dict:
    return {str(value): _aggregate([r for r in records if r[key] == value])
            for value in sorted({r[key] for r in records})}


@torch.no_grad()
def evaluate_seed(args, seed: int, loader) -> dict:
    name = f'slot_h64_l4_k13_bs16_lr0.001_mse_s{seed}_best.pt'
    ckpt = os.path.join(args.ckpt_dir, name)
    if not os.path.exists(ckpt):
        raise FileNotFoundError(ckpt)
    model, arch, _ = build_model_from_ckpt(ckpt, C.DEVICE)
    if arch != 'slot':
        raise ValueError(f'Expected slot, got {arch}')
    records = {mode: [] for mode in ERROR_MODES}
    for batch_index, (mix, sources, _occ, k, snr, mods, carriers) in enumerate(loader):
        carriers_np = carriers.numpy()
        src_np = sources.numpy()
        mods_np = mods.numpy()
        k_np = k.numpy()
        snr_np = np.asarray(snr)
        mix = mix.to(C.DEVICE)
        slots, occ_logits, _ = model(mix)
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
                others = [s for q, s in enumerate(srcs) if q != i]
                waveform = {
                    'si_sdri_db': (_si_sdr_np(estimates[j], srcs[i])
                                   - _si_sdr_np(mix_np[b, 0], srcs[i])),
                    'output_sir_db': _sir_np(estimates[j], srcs[i], others),
                }
                for mode, error in ERROR_MODES.items():
                    kwargs = dict(error)
                    if 'phase_error_deg' in kwargs:
                        kwargs['phase_error_deg'] *= 1 if b % 2 == 0 else -1
                    ser, ber = compute_ser_ber_compensated(
                        torch.from_numpy(estimates[j]), torch.from_numpy(srcs[i]),
                        mod_type=mod_name,
                        sample_rate=C.SignalConfig.sample_rate,
                        n_symbols=C.SignalConfig.n_symbols,
                        roll_off=C.SignalConfig.roll_off,
                        num_taps=C.SignalConfig.num_taps,
                        carrier_freq=float(carriers_np[b, i]),
                        **kwargs)
                    records[mode].append({
                        'k': kt, 'snr': float(snr_np[b]), 'mod': mod_name,
                        'ser': ser, 'ber': ber, **waveform,
                    })
    return {
        'seed': seed,
        'checkpoint': name,
        'slot_selection': 'oracle-K top occupancy; K=2 throughout',
        'pairing': 'Hungarian on SI-SDR, fixed across all receiver-error modes',
        'modes': {mode: {
            **_aggregate(run_records),
            'per_snr': _group(run_records, 'snr'),
            'per_mod': _group(run_records, 'mod'),
        } for mode, run_records in records.items()},
    }


def _mean_std(values: list[float]) -> list[float]:
    return [float(np.mean(values)), float(np.std(values))]


def summarize(runs: list[dict]) -> dict:
    output = {}
    for mode in ERROR_MODES:
        ser = [r['modes'][mode]['ser'] for r in runs]
        ber = [r['modes'][mode]['ber'] for r in runs]
        output[mode] = {
            'n_seeds': len(runs),
            'ser_mean_std': _mean_std(ser),
            'ber_mean_std': _mean_std(ber),
            'delta_ser_vs_fixed_pp': _mean_std([
                100 * (r['modes'][mode]['ser'] - r['modes']['fixed']['ser'])
                for r in runs]),
            'delta_ber_vs_fixed_pp': _mean_std([
                100 * (r['modes'][mode]['ber'] - r['modes']['fixed']['ber'])
                for r in runs]),
        }
    output['waveform_metrics'] = {
        'si_sdri_db': _mean_std([r['modes']['fixed']['si_sdri_db'] for r in runs]),
        'output_sir_db': _mean_std([
            r['modes']['fixed']['output_sir_db'] for r in runs]),
        'invariant_across_error_modes_by_construction': True,
    }
    return output


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_per_cell', type=int,
                        default=C.DataConfig.test_n_per_cell)
    parser.add_argument('--snr_points', type=float, nargs='+',
                        default=C.SignalConfig.snr_test_points)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    parser.add_argument('--ckpt_dir', default=C.CHECKPOINT_DIR)
    parser.add_argument('--out_dir', default=os.path.join(
        C.RESULTS_DIR, 'review1_receiver_errors'))
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def main() -> None:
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
    ds.samples = [s for s in ds.samples if s['k'] == 2]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    print(f'Receiver-error controls: {len(ds)} K=2 bursts; seeds={args.seeds}; '
          f'{len(ERROR_MODES)} modes', flush=True)
    runs = []
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f'mse_s{seed}.json')
        if os.path.exists(path) and not args.force:
            with open(path) as fh:
                result = json.load(fh)
            print(f'skip existing {path}', flush=True)
        else:
            result = evaluate_seed(args, seed, loader)
            with open(path, 'w') as fh:
                json.dump(result, fh, indent=2)
            print(f'saved {path}', flush=True)
        runs.append(result)
        print(f"  seed {seed}: fixed SER={result['modes']['fixed']['ser']:.4f}; "
              f"CFO+5Hz SER={result['modes']['cfo_+5Hz']['ser']:.4f}; "
              f"timing+8 SER={result['modes']['timing_8samples']['ser']:.4f}",
              flush=True)
    payload = {
        'design': {
            'test_seed': C.DataConfig.test_seed,
            'n_per_cell': args.n_per_cell,
            'snr_points': args.snr_points,
            'k': 2,
            'modes': ERROR_MODES,
            'phase_error_sign': 'alternates by batch-local burst index',
            'scope': ('receiver-side estimation-error controls; not an '
                      'asynchronous-channel or hardware deployment validation'),
        },
        'summary': summarize(runs),
    }
    path = os.path.join(args.out_dir, 'summary.json')
    with open(path, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f'saved {path}', flush=True)


if __name__ == '__main__':
    main()
