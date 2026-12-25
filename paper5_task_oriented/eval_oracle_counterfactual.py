"""Paper 5 — oracle residual-attenuation counterfactual.

For every test mixture, the generator exposes the exact decomposition
    y = w_k s_k + I_k + n,  I_k = sum_{j != k} w_j s_j.
Two oracle estimators vary only the residual:
    all_residual      : w_k s_k + rho (I_k + n)
    interference_only : w_k s_k + rho I_k + n.
The attenuation grid includes rho=0 (perfect cancellation).  This directly
tests whether output-SIR/SINR gains can move compensated SER/BER when the
separator's limited interference suppression is removed by a genie.

The dataset reproduces the main deterministic test stream (seed 99999),
including the skipped K=4 draws so K<=3 samples remain identical.  No model
or retraining is required.  In addition to waveform SI-SDRi/projection SIR,
we measure the exact post-matched-filter symbol-grid SINR from the known
components.  Closed-form AWGN SER references are supplied for BPSK/QPSK/
16QAM; 8PSK uses a seeded Monte-Carlo reference.

Usage:
    python eval_oracle_counterfactual.py --n_per_cell 2 --snr_points 0 20 \
        --theory_samples 20000 --out results/oracle_counterfactual_smoke.json
    python eval_oracle_counterfactual.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from scipy.special import erfc

import config as C
from data_generator_vark import (
    CommBSSVarKTestDataset,
    IDX_TO_MOD,
    MOD_TYPES,
    generate_vark_mixture,
)
from evaluate import _si_sdr_np, _sir_np
from ser_comp import GRAY_BITS, ser_comp_one
from utils import _get_constellation

ATTENUATIONS_DB = [0.0, 3.0, 6.0, 10.0, 15.0, 20.0, float('inf')]
ARMS = ['all_residual', 'interference_only']
GAMMA_GRID_DB = [-10.0, -5.0, 0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 25.0, 30.0]


class OracleCounterfactualDataset:
    """Main-test-stream mixtures with exact weights and additive noise."""

    def __init__(self, n_per_cell: int, snr_points: list[float],
                 seed: int = C.DataConfig.test_seed):
        self.samples = []
        stashed = np.random.get_state()
        try:
            np.random.seed(seed)
            for snr in snr_points:
                for k in (1, 2, 3, 4):
                    for _ in range(n_per_cell):
                        mods = [str(np.random.choice(MOD_TYPES)) for _ in range(k)]
                        carriers = C.SignalConfig.carrier_base + np.random.uniform(
                            *C.SignalConfig.freq_gap_range, size=k)
                        weights = np.random.uniform(0.4, 0.6, size=k)
                        mix, srcs, mod_idx, true_carriers = generate_vark_mixture(
                            C.SignalConfig.signal_length,
                            C.SignalConfig.sample_rate, float(snr), MOD_TYPES, k,
                            carrier_base=C.SignalConfig.carrier_base,
                            freq_gap_range=C.SignalConfig.freq_gap_range,
                            n_symbols=C.SignalConfig.n_symbols,
                            roll_off=C.SignalConfig.roll_off,
                            num_taps=C.SignalConfig.num_taps,
                            apply_fading=C.SignalConfig.apply_fading,
                            fading_taps=C.SignalConfig.fading_taps,
                            mods=mods, carriers=carriers, weights=weights,
                            return_carriers=True)
                        if k > 3:
                            continue
                        sources = np.asarray(srcs, dtype=np.complex64)
                        clean = np.zeros(C.SignalConfig.signal_length,
                                         dtype=np.complex64)
                        for w, src in zip(weights, sources):
                            clean = clean + w * src
                        self.samples.append({
                            'mixture': mix,
                            'sources': sources,
                            'noise': mix - clean,
                            'weights': weights,
                            'mods': np.asarray(mod_idx),
                            'carriers': np.asarray(true_carriers),
                            'k': k,
                            'snr': float(snr),
                        })
        finally:
            np.random.set_state(stashed)

    def __len__(self):
        return len(self.samples)


def _matched_symbols(x: np.ndarray, osc: np.ndarray, rrc: np.ndarray,
                     sps: int, n_symbols: int) -> np.ndarray:
    mf = np.convolve(x * osc, rrc, mode='same')
    return mf[0::sps][:n_symbols]


def _prepare_pair(sample: dict, target_idx: int) -> dict:
    sources = sample['sources']
    weights = sample['weights']
    target = weights[target_idx] * sources[target_idx]
    interference = np.zeros_like(target)
    for j, src in enumerate(sources):
        if j != target_idx:
            interference = interference + weights[j] * src
    noise = sample['noise']
    T = len(target)
    n_symbols = C.SignalConfig.n_symbols
    sps = T // n_symbols
    from data_generator import rrc_filter
    rrc = rrc_filter(C.SignalConfig.num_taps, C.SignalConfig.roll_off, sps)
    t = np.arange(T) / C.SignalConfig.sample_rate
    osc = np.exp(-2j * np.pi * sample['carriers'][target_idx] * t)
    return {
        'target': target,
        'interference': interference,
        'noise': noise,
        'target_syms': _matched_symbols(target, osc, rrc, sps, n_symbols),
        'interference_syms': _matched_symbols(
            interference, osc, rrc, sps, n_symbols),
        'noise_syms': _matched_symbols(noise, osc, rrc, sps, n_symbols),
        'ref_syms': _matched_symbols(
            sources[target_idx], osc, rrc, sps, n_symbols),
    }


def _score_prepared(sample: dict, target_idx: int, prepared: dict,
                    arm: str, attenuation_db: float) -> dict:
    rho = 0.0 if np.isinf(attenuation_db) else 10 ** (-attenuation_db / 20)
    noise_scale = rho if arm == 'all_residual' else 1.0
    residual = rho * prepared['interference'] + noise_scale * prepared['noise']
    est = prepared['target'] + residual
    residual_syms = (rho * prepared['interference_syms']
                     + noise_scale * prepared['noise_syms'])
    est_syms = prepared['target_syms'] + residual_syms
    ref_syms = prepared['ref_syms']

    est_u = est_syms / (np.sqrt(np.mean(np.abs(est_syms) ** 2)) + 1e-10)
    ref_u = ref_syms / (np.sqrt(np.mean(np.abs(ref_syms) ** 2)) + 1e-10)
    z = np.sum(ref_u * np.conj(est_u)) / (np.sum(np.abs(est_u) ** 2) + 1e-10)
    est_u = est_u * np.exp(1j * np.angle(z))
    mod_id = int(sample['mods'][target_idx])
    mod_name = IDX_TO_MOD[mod_id]
    const = _get_constellation(mod_name)
    est_labels = np.argmin(np.abs(est_u[:, None] - const[None, :]), axis=1)
    ref_labels = np.argmin(np.abs(ref_u[:, None] - const[None, :]), axis=1)
    bits = GRAY_BITS[mod_name]

    src = sample['sources'][target_idx]
    others = [s for j, s in enumerate(sample['sources']) if j != target_idx]
    target_power = np.sum(np.abs(prepared['target_syms']) ** 2)
    residual_power = np.sum(np.abs(residual_syms) ** 2)
    gamma_db = 10 * np.log10(target_power / residual_power) \
        if residual_power > 0 else float('inf')
    return {
        'k': int(sample['k']),
        'snr': float(sample['snr']),
        'mod': mod_name,
        'arm': arm,
        'attenuation_db': attenuation_db,
        'si_sdri': _si_sdr_np(est, src) - _si_sdr_np(sample['mixture'], src),
        'output_sir_db': _sir_np(est, src, others),
        'symbol_sinr_db': float(gamma_db),
        'ser': float(np.mean(est_labels != ref_labels)),
        'ber': float(np.mean(bits[est_labels] != bits[ref_labels])),
    }


def _finite_mean(records: list[dict], key: str):
    values = [r[key] for r in records if np.isfinite(r[key])]
    return float(np.mean(values)) if values else None


def _aggregate(records: list[dict]) -> dict:
    return {
        'n_pairs': len(records),
        'ser': float(np.mean([r['ser'] for r in records])),
        'ber': float(np.mean([r['ber'] for r in records])),
        'si_sdri_db': _finite_mean(records, 'si_sdri'),
        'output_sir_db': _finite_mean(records, 'output_sir_db'),
        'symbol_sinr_db': _finite_mean(records, 'symbol_sinr_db'),
    }


def _group_summary(records: list[dict], key: str) -> dict:
    values = sorted({r[key] for r in records})
    return {str(v): _aggregate([r for r in records if r[key] == v])
            for v in values}


def _q(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def _awgn_ser_reference(n_8psk: int) -> dict:
    gamma = 10 ** (np.asarray(GAMMA_GRID_DB) / 10)
    out = {
        'BPSK': _q(np.sqrt(2 * gamma)),
        'QPSK': 1 - (1 - _q(np.sqrt(gamma))) ** 2,
        '16QAM': 1 - (1 - 1.5 * _q(np.sqrt(gamma / 5))) ** 2,
    }
    rng = np.random.default_rng(20261220)
    const = _get_constellation('8PSK')
    mc = []
    for g in gamma:
        labels = rng.integers(0, len(const), size=n_8psk)
        noise = (rng.standard_normal(n_8psk)
                 + 1j * rng.standard_normal(n_8psk)) / np.sqrt(2 * g)
        received = const[labels] + noise
        decided = np.argmin(np.abs(received[:, None] - const[None, :]), axis=1)
        mc.append(float(np.mean(decided != labels)))
    out['8PSK'] = np.asarray(mc)
    return {
        'gamma_db': GAMMA_GRID_DB,
        'ser_by_mod': {m: [float(v) for v in values]
                       for m, values in out.items()},
        'method': ('closed-form AWGN for BPSK/QPSK/16QAM; '
                   f'8PSK Monte Carlo, {n_8psk} symbols per grid point, '
                   'seed 20261220'),
    }


def _atten_key(value: float) -> str:
    return 'inf' if np.isinf(value) else str(int(value))


def run_smoke_checks() -> None:
    snrs = [0, 20]
    ours = OracleCounterfactualDataset(n_per_cell=2, snr_points=snrs)
    reference = CommBSSVarKTestDataset(
        n_per_cell=2, snr_points=snrs, mod_types=MOD_TYPES,
        k_lo=1, k_hi=3, k_extrap=4, k_slots=4,
        signal_length=C.SignalConfig.signal_length,
        sample_rate=C.SignalConfig.sample_rate,
        carrier_base=C.SignalConfig.carrier_base,
        freq_gap_range=C.SignalConfig.freq_gap_range,
        seed=C.DataConfig.test_seed, return_carriers=True)
    ref_samples = [s for s in reference.samples if s['k'] <= 3]
    assert len(ours.samples) == len(ref_samples)
    for got, expected in zip(ours.samples, ref_samples):
        assert np.array_equal(got['mixture'], expected['mixture'][0].numpy())
        for j in range(got['k']):
            assert np.array_equal(got['sources'][j],
                                  expected['sources'][j, 0].numpy())

    sample = ours.samples[0]
    prepared = _prepare_pair(sample, 0)
    mixture_score = _score_prepared(sample, 0, prepared, 'all_residual', 0.0)
    direct_ser, direct_ber = ser_comp_one(
        torch.from_numpy(sample['mixture']), torch.from_numpy(sample['sources'][0]),
        int(sample['mods'][0]), float(sample['carriers'][0]))
    assert mixture_score['ser'] == direct_ser
    assert mixture_score['ber'] == direct_ber
    clean_score = _score_prepared(
        sample, 0, prepared, 'all_residual', float('inf'))
    assert clean_score['ser'] == 0.0 and clean_score['ber'] == 0.0
    for mod in MOD_TYPES:
        for timing in (False, True):
            for phase in (False, True):
                from ser_comp import compute_ser_ber_compensated
                ser, ber = compute_ser_ber_compensated(
                    torch.from_numpy(sample['sources'][0]),
                    torch.from_numpy(sample['sources'][0]), mod_type=mod,
                    sample_rate=C.SignalConfig.sample_rate,
                    n_symbols=C.SignalConfig.n_symbols,
                    roll_off=C.SignalConfig.roll_off,
                    num_taps=C.SignalConfig.num_taps,
                    carrier_freq=float(sample['carriers'][0]),
                    timing_search=timing, phase_tracking=phase)
                assert ser == 0.0 and ber == 0.0

    from ser_comp import compute_ser_ber_compensated
    src = sample['sources'][0]
    mod = IDX_TO_MOD[int(sample['mods'][0])]
    def controlled_score(waveform, timing=False, phase=False):
        return compute_ser_ber_compensated(
            torch.from_numpy(waveform), torch.from_numpy(src), mod_type=mod,
            sample_rate=C.SignalConfig.sample_rate,
            n_symbols=C.SignalConfig.n_symbols,
            roll_off=C.SignalConfig.roll_off,
            num_taps=C.SignalConfig.num_taps,
            carrier_freq=float(sample['carriers'][0]),
            timing_search=timing, phase_tracking=phase)
    delayed = np.roll(src, 3)
    assert controlled_score(delayed, timing=True)[0] <= \
        controlled_score(delayed)[0]
    t = np.arange(len(src))
    warped = src * np.exp(0.5j * np.sin(2 * np.pi * t / 512))
    assert controlled_score(warped, phase=True)[0] <= \
        controlled_score(warped)[0]
    print('Oracle dataset parity, mixture parity, clean identity, and '
          'receiver-control identity/response checks passed.', flush=True)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_per_cell', type=int, default=C.DataConfig.test_n_per_cell)
    p.add_argument('--snr_points', type=float, nargs='+',
                   default=C.SignalConfig.snr_test_points)
    p.add_argument('--theory_samples', type=int, default=1000000)
    p.add_argument('--out', default=os.path.join(
        C.RESULTS_DIR, 'oracle_counterfactual.json'))
    return p.parse_args()


def main():
    args = get_args()
    run_smoke_checks()
    ds = OracleCounterfactualDataset(args.n_per_cell, args.snr_points)
    print(f'Oracle counterfactual: {len(ds)} mixtures, '
          f'{args.n_per_cell} per (SNR,K) cell', flush=True)
    grouped = {(arm, a): [] for arm in ARMS for a in ATTENUATIONS_DB}
    for i, sample in enumerate(ds.samples):
        for target_idx in range(sample['k']):
            prepared = _prepare_pair(sample, target_idx)
            for arm in ARMS:
                for attenuation in ATTENUATIONS_DB:
                    grouped[(arm, attenuation)].append(_score_prepared(
                        sample, target_idx, prepared, arm, attenuation))
        if (i + 1) % 100 == 0 or i + 1 == len(ds):
            print(f'  scored {i + 1}/{len(ds)} mixtures', flush=True)

    results = {}
    for (arm, attenuation), records in grouped.items():
        key = f'{arm}__{_atten_key(attenuation)}'
        results[key] = {
            'arm': arm,
            'attenuation_db': attenuation,
            **_aggregate(records),
            'per_k': _group_summary(records, 'k'),
            'per_snr': _group_summary(records, 'snr'),
            'per_mod': _group_summary(records, 'mod'),
        }
    payload = {
        'design': {
            'test_seed': C.DataConfig.test_seed,
            'n_per_cell': args.n_per_cell,
            'snr_points': args.snr_points,
            'attenuations_db': ATTENUATIONS_DB,
            'arms': ARMS,
            'receiver': 'published fixed-grid, burst-phase compensated receiver',
        },
        'results': results,
        'awgn_reference': _awgn_ser_reference(args.theory_samples),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'saved {args.out}', flush=True)
    for arm in ARMS:
        for attenuation in ATTENUATIONS_DB:
            r = results[f'{arm}__{_atten_key(attenuation)}']
            print(f'{arm:18s} att={_atten_key(attenuation):>3s} dB  '
                  f'SIR={r["output_sir_db"]!s:>8s}  '
                  f'SINR={r["symbol_sinr_db"]!s:>8s}  '
                  f'SER={r["ser"]:.4f}  BER={r["ber"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
